"""历史对照 P/D 相位互斥调度器（PhaseExclusiveIterationScheduler：prefill-first /
token-budget / chunked-prefill）的单元测试（纯 Python，无需模型）。"""

from collections.abc import Sequence
from itertools import pairwise

import pytest

from mini_infra.config import (
    BatchingMethod,
    BatchingPolicy,
    ChunkedPrefillConfig,
    DenseCacheConfig,
    EngineConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    TokenBudgetConfig,
)
from mini_infra.core import (
    BaseIterationScheduler,
    KVCacheManager,
    Request,
    RequestState,
    RequestStatus,
    ScheduledRequest,
    SchedulePhase,
    SchedulerOutput,
)
from mini_infra.core.legacy import (
    NULL_KV_CACHE_MANAGER,
    PhaseExclusiveIterationScheduler,
)

CONTINUOUS = BatchingMethod.CONTINUOUS


def make_states(arrivals: list[float]) -> list[RequestState]:
    return [
        RequestState(Request(i, (1, 2, 3), 4, arrival))
        for i, arrival in enumerate(arrivals)
    ]


def make_states_with_prompt_lens(prompt_lens: list[int]) -> list[RequestState]:
    return [
        RequestState(Request(i, tuple(range(1, n + 1)), 4))
        for i, n in enumerate(prompt_lens)
    ]


def indices(states: Sequence[RequestState]) -> list[int]:
    return [state.request.request_idx for state in states]


def item_indices(out: SchedulerOutput) -> list[int]:
    return [item.state.request.request_idx for item in out.scheduled_items]


def prefill_items(out: SchedulerOutput) -> list[ScheduledRequest]:
    return list(out.scheduled_items[out.num_decode_items :])


def chunk_ranges(out: SchedulerOutput) -> list[tuple[int, int, int]]:
    return [
        (item.state.request.request_idx, item.start, item.end)
        for item in prefill_items(out)
    ]


def step(scheduler: BaseIterationScheduler, clock_ms: float) -> SchedulerOutput:
    """调度一步并以占位 Token 推进状态（chunked 中间 chunk 不产出 Token）。"""
    out = scheduler.schedule(clock_ms)
    assert out is not None
    num_tokens = sum(item.should_sample for item in out.scheduled_items)
    scheduler.commit_step(
        out, [(7,)] * num_tokens, clock_ms, eos_token_id=None, stop_on_eos=False
    )
    return out


def make_phase_exclusive_scheduler(
    *,
    policy: BatchingPolicy,
    capacity: int = 2,
    batching_method: BatchingMethod = CONTINUOUS,
    block_size: int = 16,
    num_blocks: int | None = None,
    is_prefix_caching_enabled: bool = False,
) -> PhaseExclusiveIterationScheduler:
    is_paged = (
        isinstance(policy, (ChunkedPrefillConfig, RaggedBatchConfig))
        or num_blocks is not None
        or is_prefix_caching_enabled
    )
    kv_cache_config = (
        PagedCacheConfig(
            block_size=block_size,
            is_prefix_caching_enabled=is_prefix_caching_enabled,
        )
        if is_paged
        else DenseCacheConfig()
    )
    resolved_num_blocks = (
        (num_blocks if num_blocks is not None else 1024) if is_paged else None
    )
    return PhaseExclusiveIterationScheduler(
        EngineConfig(
            kv_cache_config=kv_cache_config,
            batching_method=batching_method,
            scheduler_config=SchedulerConfig(
                max_running_requests=capacity, batching_policy=policy
            ),
        ),
        capacity,
        resolved_num_blocks,
    )


def test_phase_exclusive_scheduler_rejects_ragged_batch_config():
    with pytest.raises(TypeError, match="RaggedBatchConfig"):
        make_phase_exclusive_scheduler(policy=RaggedBatchConfig(8), capacity=2)


def test_phase_exclusive_scheduler_kv_cache_manager_ownership():
    dense_cfg = EngineConfig(
        DenseCacheConfig(),
        batching_method=CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )
    dense_sched = PhaseExclusiveIterationScheduler(dense_cfg, 2)
    assert dense_sched.kv_cache_manager is NULL_KV_CACHE_MANAGER
    with pytest.raises(ValueError, match="不接受 num_blocks"):
        PhaseExclusiveIterationScheduler(dense_cfg, 2, num_blocks=8)

    paged_cfg = EngineConfig(
        PagedCacheConfig(block_size=4),
        batching_method=CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )
    paged_sched = PhaseExclusiveIterationScheduler(paged_cfg, 2, num_blocks=8)
    assert isinstance(paged_sched.kv_cache_manager, KVCacheManager)
    with pytest.raises(ValueError, match="必须提供 num_blocks"):
        PhaseExclusiveIterationScheduler(paged_cfg, 2)


def test_phase_exclusive_scheduler_max_step_tokens():
    chunked = make_phase_exclusive_scheduler(policy=ChunkedPrefillConfig(32), capacity=2)
    assert chunked.max_step_tokens(num_blocks=64, block_size=16) == 32

    for policy in (PrefillFirstConfig(), TokenBudgetConfig(32)):
        scheduler = make_phase_exclusive_scheduler(policy=policy, capacity=2)
        assert scheduler.max_step_tokens(num_blocks=64, block_size=16) == 63 * 16


def test_scheduler_prefill_first_decisions():
    scheduler = make_phase_exclusive_scheduler(policy=PrefillFirstConfig(), capacity=2)
    states = make_states([0.0, 0.0, 0.0])
    scheduler.add_requests(states)
    assert scheduler.has_unfinished_requests

    # 1. 有就绪请求且有 free batch slot：按 FCFS 前缀（受 batch slot 数截断）生成 PREFILL
    #    计划并原子入场
    out = scheduler.schedule(clock_ms=0.0)
    assert out == SchedulerOutput(
        phase=SchedulePhase.PREFILL,
        scheduled_items=(
            ScheduledRequest(states[0], 0, 3),
            ScheduledRequest(states[1], 0, 3),
        ),
        num_scheduled_tokens=2 * 3,
        admitted_request_ids=(0, 1),
    )
    assert len(scheduler.waiting_queue) == 1
    assert len(scheduler.running_queue) == 2
    assert [s.batch_slot_idx for s in states[:2]] == [0, 1]
    scheduler.commit_step(out, [(5,), (5,)], clock_ms=0.5)

    # 2. batch slot 用尽但存在运行中请求：生成 DECODE 计划，每个运行中请求计 1 个 Token
    out_decode = scheduler.schedule(clock_ms=1.0)
    assert out_decode == SchedulerOutput(
        phase=SchedulePhase.DECODE,
        scheduled_items=(
            ScheduledRequest(states[0], 3, 1),
            ScheduledRequest(states[1], 3, 1),
        ),
        num_scheduled_tokens=2,
        num_decode_items=2,
    )

    # 3. 既无就绪请求也无运行中请求：返回 None
    scheduler.waiting_queue.pop_batch(1)
    scheduler.running_queue.retire(list(scheduler.running_queue.requests))
    assert not scheduler.has_unfinished_requests
    assert scheduler.schedule(clock_ms=2.0) is None


@pytest.mark.parametrize("batching_method", [BatchingMethod.FIXED, BatchingMethod.NONE])
def test_scheduler_wave_barrier_blocks_admission_until_running_queue_drains(
    batching_method,
):
    scheduler = make_phase_exclusive_scheduler(
        policy=PrefillFirstConfig(),
        capacity=2,
        batching_method=batching_method,
    )
    states = make_states([0.0, 0.0, 0.0])
    scheduler.add_requests(states[:1])
    first = scheduler.schedule(clock_ms=0.0)
    assert first is not None and first.phase is SchedulePhase.PREFILL
    scheduler.commit_step(first, [(5,)], clock_ms=0.5)
    scheduler.add_requests(states[1:])

    # 仍有 free batch slot，但 wave barrier 要求 RunningQueue 排空后才入场下一波
    out = scheduler.schedule(clock_ms=1.0)
    assert out is not None and out.phase is SchedulePhase.DECODE
    scheduler.running_queue.retire(list(scheduler.running_queue.requests))
    out = scheduler.schedule(clock_ms=2.0)
    assert out is not None and out.phase is SchedulePhase.PREFILL
    assert item_indices(out) == [1, 2]


def test_scheduler_paged_admission_limited_by_free_blocks():
    # 1. block_size=4，num_blocks=4：1 个 null block + 3 个可分配块
    # Prompt 6/6/2 各需 2/2/1 块：只够队头 1 个；FCFS 不跳过队头去放 2-token 请求，且
    # schedule 内完成块分配
    scheduler_1 = make_phase_exclusive_scheduler(
        policy=PrefillFirstConfig(), capacity=8, block_size=4, num_blocks=4
    )
    assert isinstance(scheduler_1.kv_cache_manager, KVCacheManager)
    scheduler_1.add_requests(make_states_with_prompt_lens([6, 6, 2]))
    out = scheduler_1.schedule(clock_ms=0.0)
    assert out is not None and item_indices(out) == [0]
    assert scheduler_1.kv_cache_manager.num_used_blocks == 2
    assert len(scheduler_1.waiting_queue) == 2 and len(scheduler_1.running_queue) == 1

    # 2. Prompt 6/2/6 各需 2/1/2 块：前 2 个共 3 块恰好放下
    scheduler_2 = make_phase_exclusive_scheduler(
        policy=PrefillFirstConfig(), capacity=8, block_size=4, num_blocks=4
    )
    assert isinstance(scheduler_2.kv_cache_manager, KVCacheManager)
    scheduler_2.add_requests(make_states_with_prompt_lens([6, 2, 6]))
    out = scheduler_2.schedule(clock_ms=0.0)
    assert out is not None and item_indices(out) == [0, 1]
    assert scheduler_2.kv_cache_manager.num_used_blocks == 3

    # 3. 空闲块被占用后不可入场，运行队列为空时空闲返回 None
    scheduler_3 = make_phase_exclusive_scheduler(
        policy=PrefillFirstConfig(), capacity=8, block_size=4, num_blocks=4
    )
    assert scheduler_3.kv_cache_manager.allocate_slots(99, 12) is not None
    scheduler_3.add_requests(make_states_with_prompt_lens([1]))
    assert scheduler_3.schedule(clock_ms=0.0) is None


def test_scheduler_commit_step_advances_cache_length_and_frees_paged_blocks():
    scheduler = make_phase_exclusive_scheduler(
        policy=PrefillFirstConfig(), capacity=2, block_size=4, num_blocks=6
    )
    manager = scheduler.kv_cache_manager
    assert isinstance(manager, KVCacheManager)
    states = [
        RequestState(Request(0, (1, 2, 3, 4), 2)),
        RequestState(Request(1, (5, 6), 1)),
    ]
    scheduler.add_requests(states)

    # Prefill 步：请求 1 预算为 1，在 Prefill 后立即完成并归还物理块与 batch slot
    prefill_out = scheduler.schedule(clock_ms=0.0)
    assert prefill_out is not None and prefill_out.phase is SchedulePhase.PREFILL
    assert states[0].cache_length == 0  # 前向完成前 cache_length 尚未推进
    assert manager.num_used_blocks == 2
    finished_prefill = scheduler.commit_step(
        prefill_out,
        [(10,), (11,)],
        clock_ms=1.0,
        eos_token_id=None,
        stop_on_eos=False,
    )
    assert indices(finished_prefill) == [1]
    assert states[0].cache_length == 4  # commit_step 将 cache_length 推进至 chunk.end
    assert manager.num_used_blocks == 1  # 请求 1 的物理块已归还
    assert indices(scheduler.running_queue.requests) == [0]

    # Decode 步：请求 0 从 4 Token 跨越块边界分配第 2 块，commit_step 递增 cache_length 并
    # 完成回收
    decode_out = scheduler.schedule(clock_ms=1.0)
    assert decode_out is not None and decode_out.phase is SchedulePhase.DECODE
    assert manager.num_used_blocks == 2
    finished_decode = scheduler.commit_step(
        decode_out, [(12,)], clock_ms=2.0, eos_token_id=None, stop_on_eos=False
    )
    assert indices(finished_decode) == [0]
    assert states[0].cache_length == 5
    assert manager.num_used_blocks == 0
    assert not scheduler.has_unfinished_requests


def test_scheduler_prefill_first_has_no_decode_protection():
    scheduler = make_phase_exclusive_scheduler(policy=PrefillFirstConfig(), capacity=4)
    states = make_states_with_prompt_lens([3, 5, 9])
    scheduler.add_requests(states[:1])

    first = scheduler.schedule(clock_ms=0.0)
    assert first is not None and first.phase is SchedulePhase.PREFILL
    scheduler.commit_step(first, [(5,)], clock_ms=0.5)
    scheduler.add_requests(states[1:])
    second = scheduler.schedule(clock_ms=1.0)
    assert second is not None and second.phase is SchedulePhase.PREFILL
    assert item_indices(second) == [1, 2]
    assert second.num_scheduled_tokens == 2 * 9


def test_scheduler_token_budget_decisions():
    """验证 token-budget 调度决策：padded token 预算、decode protection 与 oversize
    prefill。"""
    # prefill-first：free batch slot 内整批入场
    pf_scheduler = make_phase_exclusive_scheduler(policy=PrefillFirstConfig(), capacity=4)
    pf_scheduler.running_queue.admit(
        [RequestState(Request(99, (11, 12), 4), cache_length=2)], clock_ms=0.0
    )
    pf_scheduler.add_requests(make_states_with_prompt_lens([3, 5, 9]))
    decision = pf_scheduler.schedule(clock_ms=0.0)
    assert decision is not None and decision.phase is SchedulePhase.PREFILL
    assert item_indices(decision) == [0, 1, 2]
    assert not decision.is_oversize_prefill

    # token-budget=6：[3] 计 3 ≤ 6；[3, 5] 计 2 × 5 = 10 > 6，只取队头
    budgeted = make_phase_exclusive_scheduler(policy=TokenBudgetConfig(6), capacity=4)
    budgeted.running_queue.admit(
        [RequestState(Request(99, (11, 12), 4), cache_length=2)], clock_ms=0.0
    )
    budgeted.add_requests(make_states_with_prompt_lens([3, 5, 9]))
    decision = budgeted.schedule(clock_ms=0.0)
    assert decision is not None and decision.phase is SchedulePhase.PREFILL
    assert item_indices(decision) == [0]
    assert decision.num_scheduled_tokens == 3
    assert not decision.is_oversize_prefill
    budgeted.commit_step(decision, [(5,)], clock_ms=0.5)

    # 上一步是 PREFILL 且 RunningQueue 非空：decode protection 强制 DECODE
    decision = budgeted.schedule(clock_ms=1.0)
    assert decision is not None and decision.phase is SchedulePhase.DECODE
    assert decision.num_scheduled_tokens == len(budgeted.running_queue)
    assert not decision.is_oversize_prefill

    # 队头单独超预算：oversize prefill 独自执行，避免永久阻塞 FCFS 队列
    oversize = make_phase_exclusive_scheduler(policy=TokenBudgetConfig(6), capacity=4)
    oversize.add_requests(make_states_with_prompt_lens([3, 5, 9])[2:])
    decision = oversize.schedule(clock_ms=0.0)
    assert decision is not None and decision.phase is SchedulePhase.PREFILL
    assert item_indices(decision) == [2]
    assert decision.num_scheduled_tokens == 9
    assert decision.is_oversize_prefill


@pytest.mark.parametrize(
    ("prompt_lens", "token_budget", "capacity", "expected", "is_oversize"),
    [
        # padded 计费：2、2×3、3×3 = 9 恰好等于预算（含边界），第 4 个请求 4×3 = 12 超预算
        ([2, 3, 3, 1], 9, 4, [0, 1, 2], False),
        # FCFS 不跳过队头：[4, 8] 计 16 > 8 即停，即使后面的 1 Token 请求放得下
        ([4, 8, 1], 8, 3, [0], False),
        # 与 batch slot 约束取交集：预算充足时由 free batch slot 数截断
        ([1, 1, 1, 1], 100, 2, [0, 1], False),
        # 队头单独恰好等于预算：不算 oversize
        ([5, 1], 5, 2, [0], False),
        # oversize prefill：队头 7 > 预算 5，单独放行
        ([7, 1], 5, 2, [0], True),
    ],
)
def test_scheduler_token_budget_selects_fcfs_prefix(
    prompt_lens, token_budget, capacity, expected, is_oversize
):
    scheduler = make_phase_exclusive_scheduler(
        policy=TokenBudgetConfig(token_budget), capacity=capacity
    )
    scheduler.add_requests(make_states_with_prompt_lens(prompt_lens))
    out = scheduler.schedule(clock_ms=0.0)

    assert out is not None and out.phase is SchedulePhase.PREFILL
    assert item_indices(out) == expected
    assert out.num_scheduled_tokens == len(expected) * max(
        prompt_lens[i] for i in expected
    )
    assert out.is_oversize_prefill is is_oversize


def test_scheduler_token_budget_with_paged_admission_takes_intersection():
    # 3 个可分配块：Prompt 4/4/4 各需 1 块 -> KV 显存允许 3 个；预算 8 只允许 2 个（3 × 4
    # = 12 > 8）
    scheduler = make_phase_exclusive_scheduler(
        policy=TokenBudgetConfig(8), capacity=4, block_size=4, num_blocks=4
    )
    scheduler.add_requests(make_states_with_prompt_lens([4, 4, 4]))
    out = scheduler.schedule(clock_ms=0.0)
    assert out is not None and item_indices(out) == [0, 1]


def test_scheduler_token_budget_decode_protection_lifecycle():
    # 预算 2：每次 Prefill 只放 1 个 2-token 请求
    scheduler = make_phase_exclusive_scheduler(policy=TokenBudgetConfig(2), capacity=2)
    scheduler.add_requests(make_states_with_prompt_lens([2, 2, 2]))

    # PREFILL -> (running 非空) DECODE -> PREFILL：decode protection 只阻止紧邻的第二个
    # PREFILL
    first = step(scheduler, 0.0)
    assert first.phase is SchedulePhase.PREFILL
    second = step(scheduler, 1.0)
    assert second.phase is SchedulePhase.DECODE
    third = step(scheduler, 2.0)
    assert third.phase is SchedulePhase.PREFILL

    # 刚入场的请求在 Prefill 当步全部结束（RunningQueue 为空）：允许紧接着再 PREFILL
    scheduler.running_queue.retire(list(scheduler.running_queue.requests))
    fourth = step(scheduler, 3.0)
    assert fourth.phase is SchedulePhase.PREFILL

    # 两队列均为空：空闲返回 None
    scheduler.running_queue.retire(list(scheduler.running_queue.requests))
    assert scheduler.schedule(clock_ms=4.0) is None


# ---------------------------------------------------------------------------
# chunked-prefill：Prompt 按 token budget 硬预算切 chunk，跨步推进
# ---------------------------------------------------------------------------


def chunked_scheduler(
    token_budget: int,
    capacity: int,
    *,
    block_size: int = 16,
    num_blocks: int = 1024,
) -> PhaseExclusiveIterationScheduler:
    return make_phase_exclusive_scheduler(
        policy=ChunkedPrefillConfig(token_budget),
        capacity=capacity,
        block_size=block_size,
        num_blocks=num_blocks,
    )


def test_chunked_prefill_config_validation_and_str():
    with pytest.raises(ValueError, match="token_budget"):
        ChunkedPrefillConfig(0)
    assert str(ChunkedPrefillConfig(64)) == "chunked-prefill(token_budget=64)"


def test_chunked_prefill_splits_prompt_across_steps_with_shared_budget():
    """chunked 计划：候选数 n 时每请求 chunk 上限 token_budget // n，尾 chunk 更短；n 随请
    求进入 Decode 而减小。"""
    scheduler = chunked_scheduler(token_budget=8, capacity=4)
    scheduler.add_requests(make_states_with_prompt_lens([10, 10, 3]))

    first = step(scheduler, 0.0)  # n=3 -> 上限 2
    assert chunk_ranges(first) == [(0, 0, 2), (1, 0, 2), (2, 0, 2)]
    assert first.num_scheduled_tokens == 3 * 2
    assert not first.is_oversize_prefill
    assert len(scheduler.waiting_queue) == 0 and len(scheduler.running_queue) == 3

    second = step(
        scheduler, 1.0
    )  # 请求 2 仅剩 1 Token（尾 chunk 更短），写满后立即产出首 Token 进入 Decode
    assert chunk_ranges(second) == [(0, 2, 4), (1, 2, 4), (2, 2, 3)]
    assert second.num_scheduled_tokens == 3 * 2

    # 请求 2 进入 Decode：decode protection 强制插入一步仅含请求 2 的 DECODE（在途 chunked
    # prefill 请求不参与）
    decode = step(scheduler, 2.0)
    assert decode.phase is SchedulePhase.DECODE
    assert item_indices(decode) == [2]
    assert decode.num_scheduled_tokens == 1

    third = step(scheduler, 3.0)  # n=2 -> 上限 4
    assert chunk_ranges(third) == [(0, 4, 8), (1, 4, 8)]
    assert third.num_scheduled_tokens == 2 * 4


def test_chunked_prefill_decode_protection_alternates_prefill_and_decode():
    scheduler = chunked_scheduler(token_budget=4, capacity=2)
    scheduler.add_requests(make_states_with_prompt_lens([2, 12]))

    phases = []
    for clock_ms in range(6):
        out = step(scheduler, float(clock_ms))
        phases.append(out.phase)
    # 请求 0 首步写满进入 Decode；此后请求 1 的 chunk 与 Decode 严格交替，不连续两步
    # PREFILL
    assert phases[0] is SchedulePhase.PREFILL
    assert phases[1:] == [
        SchedulePhase.DECODE,
        SchedulePhase.PREFILL,
        SchedulePhase.DECODE,
        SchedulePhase.PREFILL,
        SchedulePhase.DECODE,
    ]


def test_chunked_prefill_without_decoders_runs_consecutive_prefill_steps():
    scheduler = chunked_scheduler(token_budget=3, capacity=1)
    scheduler.add_requests(make_states_with_prompt_lens([7]))

    out = step(scheduler, 0.0)
    assert chunk_ranges(out) == [(0, 0, 3)]
    # 在途 chunked prefill 请求不是 Decode 请求：不触发 decode protection，可连续 PREFILL
    # 直到写满
    second = step(scheduler, 1.0)
    assert second.phase is SchedulePhase.PREFILL
    assert chunk_ranges(second) == [(0, 3, 6)]
    third = step(scheduler, 2.0)
    assert chunk_ranges(third) == [(0, 6, 7)]
    assert prefill_items(third)[0].should_sample


def test_chunked_prefill_never_exceeds_hard_budget_and_covers_every_prompt_once():
    prompt_lens = [17, 3, 9, 1, 25, 6, 12]
    budget = 7
    scheduler = chunked_scheduler(token_budget=budget, capacity=4)
    states = make_states_with_prompt_lens(prompt_lens)
    scheduler.add_requests(states)

    covered: dict[int, list[tuple[int, int]]] = {i: [] for i in range(len(prompt_lens))}
    for clock_ms in range(200):
        if not scheduler.has_unfinished_requests:
            break
        out = step(scheduler, float(clock_ms))
        if out.phase is SchedulePhase.PREFILL:
            chunks = prefill_items(out)
            assert out.num_scheduled_tokens <= budget
            assert out.num_scheduled_tokens == len(chunks) * max(
                c.num_scheduled_tokens for c in chunks
            )
            assert not out.is_oversize_prefill
            assert item_indices(out) == [c.state.request.request_idx for c in chunks]
            for chunk in chunks:
                covered[chunk.state.request.request_idx].append((chunk.start, chunk.end))
    assert not scheduler.has_unfinished_requests
    # 每个请求的 chunk 首尾相接、恰好覆盖 [0, prompt_len)
    for request_idx, ranges in covered.items():
        assert ranges[0][0] == 0 and ranges[-1][1] == prompt_lens[request_idx]
        assert all(left[1] == right[0] for left, right in pairwise(ranges))


def test_chunked_prefill_partial_chunk_produces_no_token_and_keeps_request_prefilling():
    scheduler = chunked_scheduler(token_budget=2, capacity=2)
    states = make_states_with_prompt_lens([5])
    scheduler.add_requests(states)

    out = scheduler.schedule(0.0)
    assert out is not None and chunk_ranges(out) == [(0, 0, 2)]
    assert (
        states[0].cache_length == 0 and states[0].is_prefilling
    )  # chunk 处理完前 cache_length 不推进
    assert scheduler.commit_step(out, [], 1.0) == []
    assert states[0].cache_length == 2 and states[0].is_prefilling
    assert states[0].output_token_ids == [] and states[0].first_token_ms is None
    assert scheduler.running_queue.prefilling_requests == (states[0],)
    assert scheduler.running_queue.decoding_requests == ()

    step(scheduler, 1.0)  # [2, 4)
    last = scheduler.schedule(2.0)  # [4, 5)
    assert last is not None and prefill_items(last)[0].should_sample
    assert states[0].cache_length == 4 and states[0].is_prefilling
    scheduler.commit_step(last, [(9,)], 3.0, eos_token_id=None, stop_on_eos=False)
    assert (
        not states[0].is_prefilling
        and states[0].output_token_ids == [9]
        and states[0].first_token_ms == 3.0
    )
    assert (
        states[0].cache_length == 5
    )  # 首个 Token 的 K/V 由下一步 Decode 写入，cache_length 仍为 prompt_len


def test_chunked_prefill_allocates_blocks_per_chunk():
    scheduler = chunked_scheduler(token_budget=6, capacity=2, block_size=4, num_blocks=8)
    manager = scheduler.kv_cache_manager
    assert isinstance(manager, KVCacheManager)
    scheduler.add_requests(make_states_with_prompt_lens([10]))

    step(scheduler, 0.0)  # [0, 6)：2 块
    assert manager.num_used_blocks == 2
    step(scheduler, 1.0)  # [6, 10)：累计 10 Token -> 3 块
    assert manager.num_used_blocks == 3
    assert len(manager.block_table(0)) == 3


def test_chunked_prefill_admission_reserves_blocks_of_in_flight_prompts():
    """在途请求尚未写入的 Prompt 块先行预留：新请求不能抢占，否则两个半截 Prefill 互相等块
    而卡死。"""
    scheduler = chunked_scheduler(
        token_budget=4, capacity=4, block_size=4, num_blocks=6
    )  # 5 个可分配块
    manager = scheduler.kv_cache_manager
    assert isinstance(manager, KVCacheManager)
    scheduler.add_requests(make_states_with_prompt_lens([12, 12]))  # 各需 3 块

    # 步 1：请求 0 入场（3 <= 5），请求 1 在扣除请求 0 之外仅剩 2 块 -> 不入场；chunk 上限
    # 随候选数 1 为 4
    first = step(scheduler, 0.0)
    assert chunk_ranges(first) == [(0, 0, 4)]
    assert manager.num_used_blocks == 1

    # 步 2：空闲 4 块，但请求 0 仍需追加 2 块 -> 可用 2 块，请求 1（需 3 块）仍不能入场
    second = step(scheduler, 1.0)
    assert chunk_ranges(second) == [(0, 4, 8)]
    assert len(scheduler.waiting_queue) == 1

    third = step(scheduler, 2.0)
    assert chunk_ranges(third) == [(0, 8, 12)]
    assert manager.num_used_blocks == 3
    # 请求 0 写满后释放前，剩余 2 块不足以容纳请求 1
    assert len(scheduler.waiting_queue) == 1


def test_chunked_prefill_preempts_in_flight_victim_when_blocks_run_out():
    """Decode 增长吞掉在途 chunked prefill 预留块时：驱逐尾部 Victim（recompute）并让领先
    请求完成，再恢复重算。"""
    scheduler = chunked_scheduler(
        token_budget=4, capacity=2, block_size=4, num_blocks=4
    )  # 3 个可分配块
    manager = scheduler.kv_cache_manager
    assert isinstance(manager, KVCacheManager)
    states = [
        RequestState(Request(0, (1, 2, 3, 4), 4)),  # 峰值 7 Token = 2 块
        RequestState(Request(1, tuple(range(10, 18)), 3)),  # 峰值 10 Token = 3 块
    ]
    scheduler.add_requests(states)

    first = step(scheduler, 0.0)  # Req 0 [0,2)、Req 1 [0,2)：各占 1 块，剩 1 块
    assert chunk_ranges(first) == [(0, 0, 2), (1, 0, 2)]
    step(scheduler, 1.0)  # Req 0 写满进入 Decode；Req 1 [2,4) 仍在第 1 块
    # Req 0 Decode 4->5 拿走最后 1 块；下一步 Req 1 需 [4,8) 跨第 2 块 -> 物理块不足，驱逐
    # Req 1 自身并转入 Req 0 Decode
    preempt_steps = []
    for clock_ms in range(2, 30):
        if not scheduler.has_unfinished_requests:
            break
        out = step(scheduler, float(clock_ms))
        if out.preempted_request_ids:
            preempt_steps.append(out.preempted_request_ids)

    assert not scheduler.has_unfinished_requests
    assert manager.num_used_blocks == 0
    assert preempt_steps and states[1].num_preemptions >= 1
    assert states[0].num_output_tokens == 4 and states[1].num_output_tokens == 3


def test_preemption_evicts_tail_decode_victim_prepends_waiting_and_blocks_same_step_admission():
    """Decode 跨块耗尽物理块：驱逐最新入场 Victim 回 WaitingQueue 队首，同一步禁止新入场，
    释放块后优先恢复重算。"""
    # block_size=4, num_blocks=4 -> 3 个可分配块；2 条并发请求均需峰值 2 块（总需求 4 >
    # 3）
    scheduler = make_phase_exclusive_scheduler(
        policy=PrefillFirstConfig(), capacity=2, block_size=4, num_blocks=4
    )
    manager = scheduler.kv_cache_manager
    assert isinstance(manager, KVCacheManager)
    states = [
        RequestState(Request(0, (1, 2, 3, 4), 3)),  # 峰值 6 Token = 2 块
        RequestState(Request(1, (5, 6, 7, 8), 3)),  # 峰值 6 Token = 2 块
        RequestState(Request(2, (9, 10), 2)),  # 等待中的新请求
    ]
    scheduler.add_requests(states)

    # 步 1：Req 0、Req 1 入场各占 1 块，剩 1 块；Req 2 留在 WaitingQueue
    first = step(scheduler, 0.0)
    assert item_indices(first) == [0, 1] and manager.num_used_blocks == 2

    # 步 2（Decode）：Req 0 4->5 取走最后 1 块；Req 1 4->5 缺块 -> 驱逐 Req 1 自身并放回
    # WaitingQueue 队首（在 Req 2 之前）
    second = step(scheduler, 1.0)
    assert second.phase is SchedulePhase.DECODE
    assert item_indices(second) == [0]
    assert second.preempted_request_ids == (1,)
    assert second.block_table_update.retired_batch_slots == (1,)
    assert states[1].status is RequestStatus.PREEMPTED
    assert states[1].num_preemptions == 1 and states[1].cache_length == 0
    assert states[1].admitted_ms == 0.0 and states[1].first_token_ms == 0.0
    assert indices(scheduler.waiting_queue.requests) == [1, 2]

    # 跑完所有请求：Req 1 优先于 Req 2 恢复重算并携带此前已生成的首 Token（仅原已算的 4 个
    # Token 计入重算，不含未算的第 5 个 Token）
    total_step_recomputed = 0
    for clock_ms in range(2, 20):
        if not scheduler.has_unfinished_requests:
            break
        out = step(scheduler, float(clock_ms))
        if out.num_recomputed_tokens > 0:
            total_step_recomputed += out.num_recomputed_tokens
            assert 1 not in out.admitted_request_ids
    assert total_step_recomputed == 4
    assert not scheduler.has_unfinished_requests and manager.num_used_blocks == 0
    assert all(s.status is RequestStatus.FINISHED for s in states)
    assert [s.num_output_tokens for s in states] == [3, 3, 2]
    assert states[1].num_recomputed_tokens == 4
