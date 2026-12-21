"""Stage 1 控制面（core/）Speculative Decoding 纯 CPU 单元测试（零 torch 依赖）。

覆盖：
- SpeculativeConfig 校验与字符串标识；
- RequestState.spec_token_ids、append_tokens（EOS / 预算截断）与抢占重置；
- KVCacheManager.allocate_slots / rollback_slots / num_admissible 的
  num_lookahead_tokens 预留、块内/跨块回滚与 cached block 保护；
- IterationScheduler ragged-batch 的 Decode/Verify 排序、预算预留/截断、
  remaining_output 上界、num_speculative_tokens lookahead、
  commit_step（draft_token_ids 回填/全接受/部分接受/全拒绝/EOS/prefix caching
  零污染）与抢占清理；
- core/ 全目录零 torch 导入的 AST 架构门禁。
"""

import ast
from pathlib import Path

import pytest

from mini_infra.core import (
    BatchingMethod,
    IterationScheduler,
    KVCacheManager,
    RaggedBatchConfig,
    Request,
    RequestState,
    RequestStatus,
    SchedulePhase,
    SchedulerConfig,
    SpeculativeConfig,
)
from mini_infra.core.block_manager import clamped_lookahead_tokens
from mini_infra.core.legacy import NULL_KV_CACHE_MANAGER


def _make_ragged_scheduler(
    *,
    block_size: int = 4,
    num_blocks: int = 32,
    max_running_requests: int = 4,
    token_budget: int = 16,
    is_prefix_caching_enabled: bool = False,
    num_speculative_tokens: int = 0,
) -> tuple[KVCacheManager, IterationScheduler]:
    manager = KVCacheManager(
        block_size=block_size,
        num_blocks=num_blocks,
        is_prefix_caching_enabled=is_prefix_caching_enabled,
    )
    scheduler = IterationScheduler(
        SchedulerConfig(
            max_running_requests=max_running_requests,
            batching_policy=RaggedBatchConfig(token_budget),
        ),
        BatchingMethod.CONTINUOUS,
        manager,
        num_speculative_tokens=num_speculative_tokens,
    )
    return manager, scheduler


def test_speculative_config_validation_and_str() -> None:
    cfg = SpeculativeConfig(num_speculative_tokens=4)
    assert cfg.num_speculative_tokens == 4
    assert cfg.method == "draft-model"
    assert str(cfg) == "speculative(draft-model,k=4)"

    with pytest.raises(ValueError, match="num_speculative_tokens"):
        SpeculativeConfig(num_speculative_tokens=0)
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        SpeculativeConfig(num_speculative_tokens=-2)
    with pytest.raises(ValueError, match="speculative method"):
        SpeculativeConfig(num_speculative_tokens=2, method="ngram")  # type: ignore[arg-type]


def test_request_state_append_tokens_eos_budget_and_preemption() -> None:
    state = RequestState(Request(0, (1, 2, 3), max_new_tokens=5))
    state.status = RequestStatus.RUNNING
    state.batch_slot_idx = 0
    state.spec_token_ids = [10, 11, 12]

    # 1. 批量追加未达上限且未遇 EOS
    num_emitted, is_finished = state.append_tokens([20, 21], 1.5, eos_token_id=99)
    assert (num_emitted, is_finished) == (2, False)
    assert state.output_token_ids == [20, 21]
    assert state.first_token_ms == 1.5
    assert state.token_times_ms == [1.5, 1.5]

    # 2. 抢占必须清空 spec_token_ids，但保留已确认的 all_token_ids
    state.mark_preempted()
    assert state.status is RequestStatus.PREEMPTED
    assert state.batch_slot_idx is None
    assert state.cache_length == 0
    assert state.spec_token_ids == []
    assert state.output_token_ids == [20, 21]

    # 3. 命中 EOS 立即截断，丢弃后续候选
    eos_state = RequestState(Request(1, (1, 2), max_new_tokens=6))
    num_emitted, is_finished = eos_state.append_tokens(
        [10, 99, 12, 13], 2.0, eos_token_id=99, stop_on_eos=True
    )
    assert (num_emitted, is_finished) == (2, True)
    assert eos_state.output_token_ids == [10, 99]
    assert eos_state.finish_reason == "stop"
    assert eos_state.completion_ms == 2.0

    # 4. stop_on_eos=False 忽略 EOS，按 max_new_tokens 精确截断
    budget_state = RequestState(Request(2, (1, 2), max_new_tokens=3))
    num_emitted, is_finished = budget_state.append_tokens(
        [10, 99, 12, 13], 3.0, eos_token_id=99, stop_on_eos=False
    )
    assert (num_emitted, is_finished) == (3, True)
    assert budget_state.output_token_ids == [10, 99, 12]
    assert budget_state.finish_reason == "max_tokens"

    with pytest.raises(ValueError, match="不能为空"):
        budget_state.append_tokens([], 4.0)


def test_kv_cache_manager_rollback_slots_and_prefix_cache_guard() -> None:
    manager = KVCacheManager(block_size=4, num_blocks=8, is_prefix_caching_enabled=True)
    state = RequestState(Request(0, (1, 2, 3, 4, 5, 6), max_new_tokens=8))
    allocated = manager.allocate_slots(0, 6)
    assert allocated == (1, 2)
    assert manager.num_used_blocks == 2

    # 仅将前 4 个 Token（块 1）登记为 cached block
    state.cache_length = 4
    manager.cache_blocks(state)
    assert manager.block_pool.num_cached_blocks == 1

    # 1. 块内回滚（6 -> 5）：不释块，返回 None；再分配 3 个 Token 恰填满第 2 块
    assert manager.rollback_slots(0, 5) is None
    assert manager.block_table(0) == [1, 2]
    assert manager.allocate_slots(0, 3) == ()  # 5 + 3 = 8，恰好填满第 2 块

    # 2. 跨块回滚（8 -> 4）：释放块 2，返回新块数 1
    assert manager.rollback_slots(0, 4) == 1
    assert manager.block_table(0) == [1]
    assert manager.num_used_blocks == 1
    assert manager.stats.block_release_count == 1

    # 3. 禁止回滚进入已登记的 cached block（new_num_tokens < 4）
    with pytest.raises(AssertionError, match="cached block"):
        manager.rollback_slots(0, 3)

    # 4. 越界回滚报错
    with pytest.raises(ValueError, match="rollback_slots"):
        manager.rollback_slots(0, -1)
    with pytest.raises(ValueError, match="rollback_slots"):
        manager.rollback_slots(0, 5)

    manager.free(0)
    assert manager.num_used_blocks == 0

    # 5. 未启用 prefix caching 时允许回滚至 0（逆序释块）
    plain = KVCacheManager(block_size=4, num_blocks=6, is_prefix_caching_enabled=False)
    assert plain.allocate_slots(1, 9) == (1, 2, 3)
    assert plain.rollback_slots(1, 0) == 0
    assert plain.block_table(1) == []
    assert plain.num_used_blocks == 0
    # 逆序释放 [3, 2, 1] 入 FIFO 队尾（原剩余冷块 4, 5 在前）
    assert plain.allocate_slots(2, 12) == (4, 5, 3)

    # 6. NullKVCacheManager 空操作对齐 BaseKVCacheManager
    assert NULL_KV_CACHE_MANAGER.num_admissible([state], [], num_lookahead_tokens=4) == 1
    assert NULL_KV_CACHE_MANAGER.allocate_slots(0, 2, num_lookahead_tokens=4) == ()
    assert NULL_KV_CACHE_MANAGER.rollback_slots(0, 0, num_lookahead_tokens=2) is None
    NULL_KV_CACHE_MANAGER.cache_blocks(state)


def test_kv_cache_manager_lookahead_allocate_rollback_and_admissible() -> None:
    # 1. clamped_lookahead_tokens 紧致上界：prompt_len + max_new_tokens - 2
    s_m1 = RequestState(Request(0, (1, 2, 3, 4), max_new_tokens=1))
    s_m2 = RequestState(Request(1, (1, 2, 3, 4), max_new_tokens=2))
    s_m3 = RequestState(Request(2, (1, 2, 3, 4), max_new_tokens=3))
    s_m10 = RequestState(Request(3, (1, 2, 3, 4), max_new_tokens=10))
    assert clamped_lookahead_tokens(s_m1, 4, 4) == 0
    assert clamped_lookahead_tokens(s_m2, 4, 4) == 0
    assert clamped_lookahead_tokens(s_m3, 4, 4) == 1
    assert clamped_lookahead_tokens(s_m10, 4, 4) == 4
    assert clamped_lookahead_tokens(s_m10, 10, 4) == 2
    assert clamped_lookahead_tokens(s_m10, 12, 4) == 0

    # 2. allocate_slots 分配覆盖 total_tokens + num_lookahead_tokens，但仅按
    #    total_tokens 推进有效长度；后续步在已预留块内无需重复分配
    manager = KVCacheManager(block_size=4, num_blocks=10)
    assert manager.allocate_slots(0, 4, num_lookahead_tokens=4) == (1, 2)
    assert manager.block_table(0) == [1, 2]
    assert manager.num_used_blocks == 2
    # 4 + 2 = 6，加 lookahead=2 得 8，完全落入既有 2 块，不新分配
    assert manager.allocate_slots(0, 2, num_lookahead_tokens=2) == ()
    # 6 + 1 = 7，加 lookahead=4 得 11，跨入第 3 块
    assert manager.allocate_slots(0, 1, num_lookahead_tokens=4) == (3,)
    assert manager.block_table(0) == [1, 2, 3]

    # 3. rollback_slots 按 new_num_tokens + num_lookahead_tokens 保块与释块
    assert manager.rollback_slots(0, 4, num_lookahead_tokens=4) == 2  # 保留块 1,2
    assert manager.block_table(0) == [1, 2]
    assert manager.rollback_slots(0, 4, num_lookahead_tokens=4) is None
    assert manager.rollback_slots(0, 4, num_lookahead_tokens=0) == 1  # 释放块 2
    assert manager.block_table(0) == [1]
    manager.free(0)
    assert manager.num_used_blocks == 0

    # 4. num_admissible 同时计入 prefilling_states 与 candidate_states 的 lookahead
    # num_blocks=5（4 个可用块），block_size=4
    tight = KVCacheManager(block_size=4, num_blocks=5)
    c0 = RequestState(Request(10, (1, 2, 3, 4), max_new_tokens=10))  # 需 4+4=8 -> 2 块
    c1 = RequestState(Request(11, (5, 6, 7, 8), max_new_tokens=10))  # 需 2 块
    c2 = RequestState(
        Request(12, (9, 10, 11, 12), max_new_tokens=2)
    )  # lookahead=0 -> 1 块
    assert tight.num_admissible([c0, c1, c2], [], num_lookahead_tokens=4) == 2
    assert tight.num_admissible([c2, c0, c1], [], num_lookahead_tokens=4) == 2  # 1+2<=4

    # 在途 prefilling 请求（已占 1 块，总长 6，需 6+4=10 -> 3 块，须额外预留 2 块）
    p0 = RequestState(Request(20, (1, 2, 3, 4, 5, 6), max_new_tokens=10))
    assert tight.allocate_slots(20, 4, num_lookahead_tokens=0) == (1,)
    # 剩余 3 块 - 预留 2 块 = 1 块预算：c0（需 2 块）不可入场，c2（需 1 块）可入场
    assert tight.num_admissible([c0], [p0], num_lookahead_tokens=4) == 0
    assert tight.num_admissible([c2], [p0], num_lookahead_tokens=4) == 1
    tight.free(20)

    # 5. 负值 lookahead 校验
    with pytest.raises(ValueError, match="num_lookahead_tokens"):
        manager.num_admissible([c0], [], num_lookahead_tokens=-1)
    with pytest.raises(ValueError, match="num_lookahead_tokens"):
        manager.allocate_slots(0, 1, num_lookahead_tokens=-1)
    manager.allocate_slots(0, 2)
    with pytest.raises(ValueError, match="num_lookahead_tokens"):
        manager.rollback_slots(0, 1, num_lookahead_tokens=-1)
    manager.free(0)


def test_iteration_scheduler_lookahead_and_commit_draft_token_ids() -> None:
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        _make_ragged_scheduler(num_speculative_tokens=-1)

    manager, scheduler = _make_ragged_scheduler(
        block_size=4,
        num_blocks=16,
        max_running_requests=4,
        token_budget=6,
        is_prefix_caching_enabled=True,
        num_speculative_tokens=4,
    )
    # 1. Chunked Prefill 中间块不分配 lookahead，尾块才分配 lookahead
    r0 = RequestState(Request(0, (1, 2, 3, 4, 5, 6, 7, 8), max_new_tokens=10))
    scheduler.add_requests([r0])
    out0 = scheduler.schedule(0.0)
    assert out0 is not None and not out0.scheduled_items[0].should_sample
    assert out0.scheduled_items[0].num_scheduled_tokens == 6
    assert len(manager.block_table(0)) == 2  # 仅覆盖 6 Token，无 lookahead
    scheduler.commit_step(out0, (), clock_ms=1.0, draft_token_ids=())
    assert r0.spec_token_ids == []

    # 尾块（2 Token -> end=8，should_sample=True）：lookahead=4 -> 8+4=12 -> 3 块
    out1 = scheduler.schedule(1.0)
    assert out1 is not None and out1.scheduled_items[0].should_sample
    assert len(manager.block_table(0)) == 3
    # commit_step 回填 5 个候选时夹紧至 K=4，保留 3 块且仅登记前 2 个已验证满块
    scheduler.commit_step(
        out1,
        ([10],),
        clock_ms=2.0,
        draft_token_ids=([11, 12, 13, 14, 15],),
    )
    assert r0.spec_token_ids == [11, 12, 13, 14]
    assert len(manager.block_table(0)) == 3
    assert manager.block_pool.num_cached_blocks == 2  # 第 3 块为 lookahead，绝不入 cache
    assert scheduler.flush_truncated_blocks() == ()

    # 2. Verify 4 候选（end=13，lookahead=min(4, 16-13)=3 -> 16 -> 4 块）
    out2 = scheduler.schedule(2.0)
    assert out2 is not None and out2.scheduled_items[0].num_scheduled_tokens == 5
    assert len(manager.block_table(0)) == 4
    # 首候选即拒绝（valid_cache_length=9），且本步 Draft 提前遇 EOS 仅提议 2 个 ->
    # 9 + 2 = 11 -> 收缩至 3 块，释放第 4 块并产生截断指令
    scheduler.commit_step(
        out2,
        ([99],),
        clock_ms=3.0,
        draft_token_ids=([21, 22],),
    )
    assert r0.cache_length == 9
    assert r0.spec_token_ids == [21, 22]
    assert len(manager.block_table(0)) == 3
    assert manager.block_pool.num_cached_blocks == 2  # valid=9 -> 仍仅 2 个满块

    # 3. 验证 max_new_tokens=2 的新请求在 Prefill 尾块零 lookahead（不浪费额外物理块）
    r1 = RequestState(Request(1, (20, 21, 22, 23), max_new_tokens=2))
    scheduler.add_requests([r1])
    out3 = scheduler.schedule(3.0)
    assert out3 is not None
    # r0 的旧截断指令 (slot=0, new_num_blocks=3) 随本步下发
    assert out3.truncated_blocks_by_batch_slot == ((0, 3),)
    # token_budget=6：r0 占 3 Token（Verify 2 候选），r1 仅分到 3 Token（中间块）
    assert len(out3.scheduled_items) == 2
    scheduler.commit_step(
        out3,
        ([21, 22, 23],),
        clock_ms=4.0,
        draft_token_ids=((),),  # r0 本步零新草稿 -> 收缩至 ceil(12/4)=3 块
    )
    assert r0.cache_length == 12
    assert r0.spec_token_ids == []
    assert len(manager.block_table(0)) == 3  # 4 块收缩回 3 块
    assert manager.block_pool.num_cached_blocks == 3  # 12 // 4 == 3 个已验证满块

    # r1 尾块（1 Token -> end=4，max_new_tokens=2 -> lookahead=0 -> 仅 1 块）
    out4 = scheduler.schedule(4.0)
    assert out4 is not None
    assert len(manager.block_table(1)) == 1
    # 即使传入多余 draft，remaining_output=1 时也必须夹紧为 []
    scheduler.commit_step(
        out4,
        ([100], [200]),
        clock_ms=5.0,
        draft_token_ids=([31, 32], [41, 42]),
    )
    assert r1.spec_token_ids == []
    assert len(manager.block_table(1)) == 1


def test_iteration_scheduler_lookahead_preemption_and_cleanup() -> None:
    # num_blocks=6（5 个可用块），block_size=4，K=4
    manager, scheduler = _make_ragged_scheduler(
        block_size=4,
        num_blocks=6,
        max_running_requests=2,
        token_budget=16,
        num_speculative_tokens=4,
    )
    r0 = RequestState(Request(0, (1, 2, 3, 4), max_new_tokens=6))
    r1 = RequestState(Request(1, (5, 6, 7, 8), max_new_tokens=6))
    scheduler.add_requests([r0, r1])

    # Prefill：r0 与 r1 各需 4+4=8 -> 各 2 块，共 4 块 <= 5 可用块
    out0 = scheduler.schedule(0.0)
    assert out0 is not None and len(out0.scheduled_items) == 2
    assert manager.num_used_blocks == 4
    scheduler.commit_step(
        out0,
        ([10], [20]),
        clock_ms=1.0,
        draft_token_ids=([11, 12, 13, 14], [21, 22, 23, 24]),
    )
    assert manager.num_used_blocks == 4

    # Step 1：r0 Verify 4 候选（end=9，lookahead=0 -> 需 3 块，追加 1 块 -> 满 5 块）
    # r1 Verify 4 候选同样需追加 1 块 -> 池满触发尾部抢占 r1！
    out1 = scheduler.schedule(1.0)
    assert out1 is not None
    assert out1.preempted_request_ids == (1,)
    assert r1.status is RequestStatus.PREEMPTED
    assert r1.spec_token_ids == []
    assert manager.num_used_blocks == 3  # 仅剩 r0 的 3 块

    # r0 全接受并达到 max_new_tokens=6 完成 -> 释放全部 3 块
    finished = scheduler.commit_step(
        out1,
        ([11, 12, 13, 14, 15],),
        clock_ms=2.0,
        draft_token_ids=((),),
    )
    assert finished == [r0]
    assert manager.num_used_blocks == 0

    # r1 从队首恢复重算并完成 -> 池彻底归零
    out2 = scheduler.schedule(2.0)
    assert out2 is not None and out2.scheduled_items[0].state is r1
    assert out2.scheduled_items[0].num_scheduled_tokens == 5  # 重算 prompt(4) + output(1)
    finished = scheduler.commit_step(
        out2,
        ([29],),
        clock_ms=3.0,
        eos_token_id=29,
        stop_on_eos=True,
        draft_token_ids=((),),
    )
    assert finished == [r1]
    assert manager.num_used_blocks == 0


def test_kv_cache_manager_lookahead_allocate_rollback_and_admissible() -> None:
    # 1. clamped_lookahead_tokens 紧致上界：prompt_len + max_new_tokens - 2
    s_m1 = RequestState(Request(0, (1, 2, 3, 4), max_new_tokens=1))
    s_m2 = RequestState(Request(1, (1, 2, 3, 4), max_new_tokens=2))
    s_m3 = RequestState(Request(2, (1, 2, 3, 4), max_new_tokens=3))
    s_m10 = RequestState(Request(3, (1, 2, 3, 4), max_new_tokens=10))
    assert clamped_lookahead_tokens(s_m1, 4, 4) == 0
    assert clamped_lookahead_tokens(s_m2, 4, 4) == 0
    assert clamped_lookahead_tokens(s_m3, 4, 4) == 1
    assert clamped_lookahead_tokens(s_m10, 4, 4) == 4
    assert clamped_lookahead_tokens(s_m10, 10, 4) == 2
    assert clamped_lookahead_tokens(s_m10, 12, 4) == 0

    # 2. allocate_slots 分配覆盖 total_tokens + num_lookahead_tokens，但仅按
    #    total_tokens 推进有效长度；后续步在已预留块内无需重复分配
    manager = KVCacheManager(block_size=4, num_blocks=10)
    assert manager.allocate_slots(0, 4, num_lookahead_tokens=4) == (1, 2)
    assert manager.block_table(0) == [1, 2]
    assert manager.num_used_blocks == 2
    # 4 + 2 = 6，加 lookahead=2 得 8，完全落入既有 2 块，不新分配
    assert manager.allocate_slots(0, 2, num_lookahead_tokens=2) == ()
    # 6 + 1 = 7，加 lookahead=4 得 11，跨入第 3 块
    assert manager.allocate_slots(0, 1, num_lookahead_tokens=4) == (3,)
    assert manager.block_table(0) == [1, 2, 3]

    # 3. rollback_slots 按 new_num_tokens + num_lookahead_tokens 保块与释块
    assert manager.rollback_slots(0, 4, num_lookahead_tokens=4) == 2  # 保留块 1,2
    assert manager.block_table(0) == [1, 2]
    assert manager.rollback_slots(0, 4, num_lookahead_tokens=4) is None
    assert manager.rollback_slots(0, 4, num_lookahead_tokens=0) == 1  # 释放块 2
    assert manager.block_table(0) == [1]
    manager.free(0)
    assert manager.num_used_blocks == 0

    # 4. num_admissible 同时计入 prefilling_states 与 candidate_states 的 lookahead
    # num_blocks=5（4 个可用块），block_size=4
    tight = KVCacheManager(block_size=4, num_blocks=5)
    c0 = RequestState(Request(10, (1, 2, 3, 4), max_new_tokens=10))  # 需 4+4=8 -> 2 块
    c1 = RequestState(Request(11, (5, 6, 7, 8), max_new_tokens=10))  # 需 2 块
    c2 = RequestState(Request(12, (9, 10, 11, 12), max_new_tokens=2))  # lookahead=0 -> 1 块
    assert tight.num_admissible([c0, c1, c2], [], num_lookahead_tokens=4) == 2
    assert tight.num_admissible([c2, c0, c1], [], num_lookahead_tokens=4) == 2  # 1+2<=4

    # 在途 prefilling 请求（已占 1 块，总长 6，需 6+4=10 -> 3 块，须额外预留 2 块）
    p0 = RequestState(Request(20, (1, 2, 3, 4, 5, 6), max_new_tokens=10))
    assert tight.allocate_slots(20, 4, num_lookahead_tokens=0) == (1,)
    # 剩余 3 块 - 预留 2 块 = 1 块预算：c0（需 2 块）不可入场，c2（需 1 块）可入场
    assert tight.num_admissible([c0], [p0], num_lookahead_tokens=4) == 0
    assert tight.num_admissible([c2], [p0], num_lookahead_tokens=4) == 1
    tight.free(20)

    # 5. 负值 lookahead 校验
    with pytest.raises(ValueError, match="num_lookahead_tokens"):
        manager.num_admissible([c0], [], num_lookahead_tokens=-1)
    with pytest.raises(ValueError, match="num_lookahead_tokens"):
        manager.allocate_slots(0, 1, num_lookahead_tokens=-1)
    manager.allocate_slots(0, 2)
    with pytest.raises(ValueError, match="num_lookahead_tokens"):
        manager.rollback_slots(0, 1, num_lookahead_tokens=-1)
    manager.free(0)


def test_iteration_scheduler_lookahead_and_commit_draft_token_ids() -> None:
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        _make_ragged_scheduler(num_speculative_tokens=-1)

    manager, scheduler = _make_ragged_scheduler(
        block_size=4,
        num_blocks=16,
        max_running_requests=4,
        token_budget=6,
        is_prefix_caching_enabled=True,
        num_speculative_tokens=4,
    )
    # 1. Chunked Prefill 中间块不分配 lookahead，尾块才分配 lookahead
    r0 = RequestState(Request(0, (1, 2, 3, 4, 5, 6, 7, 8), max_new_tokens=10))
    scheduler.add_requests([r0])
    out0 = scheduler.schedule(0.0)
    assert out0 is not None and not out0.scheduled_items[0].should_sample
    assert out0.scheduled_items[0].num_scheduled_tokens == 6
    assert len(manager.block_table(0)) == 2  # 仅覆盖 6 Token，无 lookahead
    scheduler.commit_step(out0, (), clock_ms=1.0, draft_token_ids=())
    assert r0.spec_token_ids == []

    # 尾块（2 Token -> end=8，should_sample=True）：lookahead=4 -> 8+4=12 -> 3 块
    out1 = scheduler.schedule(1.0)
    assert out1 is not None and out1.scheduled_items[0].should_sample
    assert len(manager.block_table(0)) == 3
    # commit_step 回填 5 个候选时夹紧至 K=4，保留 3 块且仅登记前 2 个已验证满块
    scheduler.commit_step(
        out1,
        ([10],),
        clock_ms=2.0,
        draft_token_ids=([11, 12, 13, 14, 15],),
    )
    assert r0.spec_token_ids == [11, 12, 13, 14]
    assert len(manager.block_table(0)) == 3
    assert manager.block_pool.num_cached_blocks == 2  # 第 3 块为 lookahead，绝不入 cache
    assert scheduler.flush_truncated_blocks() == ()

    # 2. Verify 4 候选（end=13，lookahead=min(4, 16-13)=3 -> 16 -> 4 块）
    out2 = scheduler.schedule(2.0)
    assert out2 is not None and out2.scheduled_items[0].num_scheduled_tokens == 5
    assert len(manager.block_table(0)) == 4
    # 首候选即拒绝（valid_cache_length=9），且本步 Draft 提前遇 EOS 仅提议 2 个 ->
    # 9 + 2 = 11 -> 收缩至 3 块，释放第 4 块并产生截断指令
    scheduler.commit_step(
        out2,
        ([99],),
        clock_ms=3.0,
        draft_token_ids=([21, 22],),
    )
    assert r0.cache_length == 9
    assert r0.spec_token_ids == [21, 22]
    assert len(manager.block_table(0)) == 3
    assert manager.block_pool.num_cached_blocks == 2  # valid=9 -> 仍仅 2 个满块

    # 3. 验证 max_new_tokens=2 的新请求在 Prefill 尾块零 lookahead（不浪费额外物理块）
    r1 = RequestState(Request(1, (20, 21, 22, 23), max_new_tokens=2))
    scheduler.add_requests([r1])
    out3 = scheduler.schedule(3.0)
    assert out3 is not None
    # r0 的旧截断指令 (slot=0, new_num_blocks=3) 随本步下发
    assert out3.truncated_blocks_by_batch_slot == ((0, 3),)
    # token_budget=6：r0 占 3 Token（Verify 2 候选），r1 仅分到 3 Token（中间块）
    assert len(out3.scheduled_items) == 2
    scheduler.commit_step(
        out3,
        ([21, 22, 23],),
        clock_ms=4.0,
        draft_token_ids=((),),  # r0 本步零新草稿 -> 收缩至 ceil(12/4)=3 块
    )
    assert r0.cache_length == 12
    assert r0.spec_token_ids == []
    assert len(manager.block_table(0)) == 3  # 4 块收缩回 3 块
    assert manager.block_pool.num_cached_blocks == 3  # 12 // 4 == 3 个已验证满块

    # r1 尾块（1 Token -> end=4，max_new_tokens=2 -> lookahead=0 -> 仅 1 块）
    out4 = scheduler.schedule(4.0)
    assert out4 is not None
    assert len(manager.block_table(1)) == 1
    # 即使传入多余 draft，remaining_output=1 时也必须夹紧为 []
    scheduler.commit_step(
        out4,
        ([100], [200]),
        clock_ms=5.0,
        draft_token_ids=([31, 32], [41, 42]),
    )
    assert r1.spec_token_ids == []
    assert len(manager.block_table(1)) == 1


def test_iteration_scheduler_lookahead_preemption_and_cleanup() -> None:
    # num_blocks=6（5 个可用块），block_size=4，K=4
    manager, scheduler = _make_ragged_scheduler(
        block_size=4,
        num_blocks=6,
        max_running_requests=2,
        token_budget=16,
        num_speculative_tokens=4,
    )
    r0 = RequestState(Request(0, (1, 2, 3, 4), max_new_tokens=6))
    r1 = RequestState(Request(1, (5, 6, 7, 8), max_new_tokens=6))
    scheduler.add_requests([r0, r1])

    # Prefill：r0 与 r1 各需 4+4=8 -> 各 2 块，共 4 块 <= 5 可用块
    out0 = scheduler.schedule(0.0)
    assert out0 is not None and len(out0.scheduled_items) == 2
    assert manager.num_used_blocks == 4
    scheduler.commit_step(
        out0,
        ([10], [20]),
        clock_ms=1.0,
        draft_token_ids=([11, 12, 13, 14], [21, 22, 23, 24]),
    )
    assert manager.num_used_blocks == 4

    # Step 1：r0 Verify 4 候选（end=9，lookahead=0 -> 需 3 块，追加 1 块 -> 满 5 块）
    # r1 Verify 4 候选同样需追加 1 块 -> 池满触发尾部抢占 r1！
    out1 = scheduler.schedule(1.0)
    assert out1 is not None
    assert out1.preempted_request_ids == (1,)
    assert r1.status is RequestStatus.PREEMPTED
    assert r1.spec_token_ids == []
    assert manager.num_used_blocks == 3  # 仅剩 r0 的 3 块

    # r0 全接受并达到 max_new_tokens=6 完成 -> 释放全部 3 块
    finished = scheduler.commit_step(
        out1,
        ([11, 12, 13, 14, 15],),
        clock_ms=2.0,
        draft_token_ids=((),),
    )
    assert finished == [r0]
    assert manager.num_used_blocks == 0

    # r1 从队首恢复重算并完成 -> 池彻底归零
    out2 = scheduler.schedule(2.0)
    assert out2 is not None and out2.scheduled_items[0].state is r1
    assert out2.scheduled_items[0].num_scheduled_tokens == 5  # 重算 prompt(4) + output(1)
    finished = scheduler.commit_step(
        out2,
        ([29],),
        clock_ms=3.0,
        eos_token_id=29,
        stop_on_eos=True,
        draft_token_ids=((),),
    )
    assert finished == [r1]
    assert manager.num_used_blocks == 0


def test_iteration_scheduler_ragged_speculative_ordering_budget_and_clamp() -> None:
    # token_budget=9：验证 Step A 排序（纯 1-Token Decode 在前，Verify 在后）、
    # 剩余预算预留、remaining_output 夹紧与 MIXED 的 num_prefill_tokens 精确计算。
    manager, scheduler = _make_ragged_scheduler(
        block_size=4, num_blocks=32, max_running_requests=4, token_budget=9
    )
    r0 = RequestState(Request(0, (1, 2), max_new_tokens=10))
    r1 = RequestState(Request(1, (3, 4), max_new_tokens=10))
    r2 = RequestState(Request(2, (5, 6), max_new_tokens=3))
    r3 = RequestState(Request(3, (7, 8, 9, 10, 11), max_new_tokens=4))
    scheduler.add_requests([r0, r1, r2])

    # Prefill r0, r1, r2（共 6 Token <= 9）
    out0 = scheduler.schedule(0.0)
    assert out0 is not None and out0.phase is SchedulePhase.PREFILL
    scheduler.commit_step(out0, ([100], [101], [102]), clock_ms=1.0)

    # r0: 4 候选（预算足够 -> 全验 4 -> 5 Token）
    # r1: 0 候选（纯 1-Token Decode -> 1 Token，须排在 Verify 之前）
    # r2: 4 候选，但 remaining_output = 3 - 1 = 2 -> 夹紧至 k <= 1（2 Token）
    # 剩余预算 = 9 - (5 + 1 + 2) = 1 -> 新入场的 r3 取 1 Token Prefill chunk！
    r0.spec_token_ids = [201, 202, 203, 204]
    r1.spec_token_ids = []
    r2.spec_token_ids = [301, 302, 303, 304]
    scheduler.add_requests([r3])

    out1 = scheduler.schedule(1.0)
    assert out1 is not None
    assert out1.phase is SchedulePhase.MIXED
    assert out1.num_decode_items == 3
    assert out1.num_prefill_chunks == 1
    assert out1.num_scheduled_tokens == 9
    assert out1.num_prefill_tokens == 1  # 仅 r3 的 1 Token，精确扣除了 1 + 5 + 2 = 8

    # 次序检查：纯 1-Token Decode (r1) 在最前，Verify (r0, r2) 在中，Prefill (r3) 在末
    assert [it.state.request.request_idx for it in out1.scheduled_items] == [1, 0, 2, 3]
    item_r1, item_r0, item_r2, item_r3 = out1.scheduled_items
    assert item_r1.num_scheduled_tokens == 1 and item_r1.scheduled_spec_token_ids == ()
    assert item_r1.num_sampled_tokens == 1
    assert item_r0.num_scheduled_tokens == 5
    assert item_r0.scheduled_spec_token_ids == (201, 202, 203, 204)
    assert item_r0.num_sampled_tokens == 5
    assert item_r2.num_scheduled_tokens == 2
    assert item_r2.scheduled_spec_token_ids == (301,)
    assert item_r2.num_sampled_tokens == 2
    assert item_r3.num_scheduled_tokens == 1 and not item_r3.should_sample
    assert item_r3.num_sampled_tokens == 0

    # 提交后验证 r2 仅剩 remaining_output == 1 时自动退化为纯 1-Token Decode
    scheduler.commit_step(
        out1,
        sampled_token_ids=([111], [201, 299], [399]),
        clock_ms=2.0,
    )
    assert r2.num_output_tokens == 2  # remaining_output = 3 - 2 = 1
    r2.spec_token_ids = [401, 402]
    r0.spec_token_ids = [501, 502, 503, 504, 505, 506]  # 远超预算 -> 按预算截断
    r1.spec_token_ids = [601, 602, 603]

    out2 = scheduler.schedule(2.0)
    assert out2 is not None
    # r0 先分：为 r1/r2 各留 1 Token -> max_tokens=7 -> k=6（共 7 Token）
    # r1 次分：为 r2 留 1 Token -> max_tokens=1 -> k=0（退化为纯 Decode）
    # r2 末分：remaining_output=1 -> k=0（纯 Decode）
    assert out2.num_scheduled_tokens == 9
    assert [it.state.request.request_idx for it in out2.scheduled_items] == [1, 2, 0]
    assert out2.scheduled_items[0].scheduled_spec_token_ids == ()
    assert out2.scheduled_items[1].scheduled_spec_token_ids == ()
    assert len(out2.scheduled_items[2].scheduled_spec_token_ids) == 6
    assert manager.num_used_blocks > 0


def test_commit_step_rollback_prefix_cache_and_eos() -> None:
    manager, scheduler = _make_ragged_scheduler(
        block_size=4,
        num_blocks=16,
        max_running_requests=2,
        token_budget=16,
        is_prefix_caching_enabled=True,
    )
    # Prompt 长度 3：Prefill 占 1 块（3 Token，未满块）
    req = RequestState(Request(0, (1, 2, 3), max_new_tokens=10))
    scheduler.add_requests([req])
    out0 = scheduler.schedule(0.0)
    assert out0 is not None
    scheduler.commit_step(out0, ([10],), clock_ms=1.0)
    assert req.cache_length == 3
    assert manager.block_pool.num_cached_blocks == 0

    # Verify 4 候选（[10, 20, 21, 22, 23]，共 5 Token -> 总长 8 -> 新分配第 2 块！）
    req.spec_token_ids = [20, 21, 22, 23]
    out1 = scheduler.schedule(1.0)
    assert out1 is not None and out1.phase is SchedulePhase.DECODE
    assert len(manager.block_table(0)) == 2
    assert manager.num_used_blocks == 2

    # 首候选即拒绝（仅产出 Correction Token 99）：
    # valid_cache_length = 4 -> 跨块释放第 2 块，仅块 1 登记为 cached block！
    finished = scheduler.commit_step(out1, ([99],), clock_ms=2.0)
    assert finished == []
    assert req.spec_token_ids == []
    assert req.cache_length == 4
    assert req.all_token_ids == [1, 2, 3, 10, 99]
    assert len(manager.block_table(0)) == 1
    assert manager.num_used_blocks == 1
    assert (
        manager.block_pool.num_cached_blocks == 1
    )  # 第 2 块的被拒候选绝不进入 prefix cache

    # 下一步 schedule 必须透传截断指令 (slot=0, new_num_blocks=1)
    req.spec_token_ids = [30, 31, 32]
    out2 = scheduler.schedule(2.0)
    assert out2 is not None
    assert out2.truncated_blocks_by_batch_slot == ((0, 1),)
    assert len(manager.block_table(0)) == 2  # 本步重新分配第 2 块用于 [99, 30, 31, 32]

    # 全接受 + Bonus 且命中 EOS 于第 2 个候选（31 == EOS）：
    # 截断后仅写出 [30, 31]，valid_cache_length = 6，完成并释放全部物理块，不遗留截断指令
    finished = scheduler.commit_step(
        out2, ([30, 31, 32, 33],), clock_ms=3.0, eos_token_id=31, stop_on_eos=True
    )
    assert finished == [req]
    assert req.finish_reason == "stop"
    assert req.output_token_ids == [10, 99, 30, 31]
    assert req.cache_length == 6
    assert manager.num_used_blocks == 0
    assert scheduler.flush_truncated_blocks() == ()
    assert scheduler.flush_retired_batch_slots() == (0,)


def test_preemption_clears_spec_tokens_and_pending_truncated_blocks() -> None:
    # num_blocks=5（4 个可分配块），block_size=4
    manager, scheduler = _make_ragged_scheduler(
        block_size=4, num_blocks=5, max_running_requests=2, token_budget=16
    )
    r0 = RequestState(Request(0, (1, 2, 3), max_new_tokens=10))
    r1 = RequestState(Request(1, (4, 5, 6), max_new_tokens=10))
    scheduler.add_requests([r0, r1])

    out0 = scheduler.schedule(0.0)
    assert out0 is not None
    scheduler.commit_step(out0, ([10], [20]), clock_ms=1.0)
    assert manager.num_used_blocks == 2  # r0 占 1 块，r1 占 1 块，剩余 2 空闲块

    # r1 发起 4 候选 Verify -> 跨块分配第 2 块，全拒回滚产生 _pending_truncated_blocks
    r1.spec_token_ids = [21, 22, 23, 24]
    out1 = scheduler.schedule(1.0)
    assert out1 is not None
    scheduler.commit_step(out1, ([11], [99]), clock_ms=2.0)
    # 此时 r0/r1 各占 1 块（cache_length=4），_pending_truncated_blocks 含 r1 的 slot=1

    # 下轮 r0 验证 8 候选（共 9 Token -> 需追加 3 块 > 剩余 2 块）-> 抢占尾部 r1！
    r0.spec_token_ids = [31, 32, 33, 34, 35, 36, 37, 38]
    r1.spec_token_ids = [41, 42]
    out2 = scheduler.schedule(2.0)
    assert out2 is not None
    assert out2.preempted_request_ids == (1,)
    assert out2.retired_batch_slots == (1,)
    # r1 被抢占退场，其旧截断指令必须已清除而非下发给 InputBatch
    assert out2.truncated_blocks_by_batch_slot == ()
    assert r1.status is RequestStatus.PREEMPTED
    assert r1.spec_token_ids == []
    assert scheduler.waiting_queue.requests[0] is r1


def test_core_modules_never_import_torch() -> None:
    """架构门禁：core/ 全目录严禁导入 torch。"""
    core_dir = Path(__file__).resolve().parents[2] / "src" / "mini_infra" / "core"
    violations: list[str] = []
    for py_path in sorted(core_dir.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "torch" or alias.name.startswith("torch."):
                        violations.append(f"{py_path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "torch" or node.module.startswith("torch."):
                    violations.append(f"{py_path.name}: from {node.module} import ...")
    assert not violations, "core/ 严禁导入 torch: " + ", ".join(violations)
