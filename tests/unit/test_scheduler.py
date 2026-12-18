"""ArrivalQueue（FCFS 到达队列）、调度策略、record_tokens 与请求规格校验的单元测试（纯
Python，无需模型）。"""

from collections.abc import Sequence

import pytest

from mini_infra.core import (
    ArrivalQueue,
    BaseKVCacheManager,
    BatchingMethod,
    ChunkedPrefillConfig,
    IterationScheduler,
    KVCacheManager,
    PrefillFirstConfig,
    RaggedBatchConfig,
    Request,
    RequestState,
    RequestStatus,
    RunningQueue,
    ScheduledRequest,
    SchedulePhase,
    SchedulerConfig,
    SchedulerOutput,
    TokenBudgetConfig,
    WaitingQueue,
    make_requests,
    prepare_schedule,
    validate_requests,
)
from mini_infra.core.legacy import NULL_KV_CACHE_MANAGER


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


def decode_indices(out: SchedulerOutput) -> list[int]:
    return [
        item.state.request.request_idx
        for item in out.scheduled_items[: out.num_decode_items]
    ]


def prefill_items(out: SchedulerOutput) -> list[ScheduledRequest]:
    return list(out.scheduled_items[out.num_decode_items :])


def test_next_arrival_and_len():
    queue = ArrivalQueue(make_states([50.0, 20.0]))
    assert len(queue) == 2
    assert queue.next_arrival_ms() == 20.0
    queue.pop_arrived(clock_ms=20.0)
    assert queue.next_arrival_ms() == 50.0
    queue.pop_arrived(clock_ms=50.0)
    with pytest.raises(IndexError):
        queue.next_arrival_ms()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"request_idx": -1, "token_ids": (1,), "max_new_tokens": 1},
        {"request_idx": 0, "token_ids": (), "max_new_tokens": 1},
        {"request_idx": 0, "token_ids": (1,), "max_new_tokens": 0},
        {
            "request_idx": 0,
            "token_ids": (1,),
            "max_new_tokens": 1,
            "arrival_ms": -1.0,
        },
    ],
)
def test_request_rejects_invalid_fields(kwargs):
    with pytest.raises(ValueError):
        Request(**kwargs)


def test_request_state_unified_tokens_is_prefilling_and_mark_preempted():
    state = RequestState(
        Request(0, (10, 11, 12), max_new_tokens=5, arrival_ms=1.0),
        status=RequestStatus.RUNNING,
        batch_slot_idx=2,
        admitted_ms=2.0,
    )
    assert state.all_token_ids == [10, 11, 12]
    assert state.num_tokens == 3 and state.num_output_tokens == 0
    assert state.output_token_ids == [] and state.is_prefilling

    # 写满 Prompt 并产出首 Token：进入 Decode（cache_length == num_tokens - 1）
    state.cache_length = 3
    assert not state.append_token(20, timestamp_ms=5.0)
    assert state.all_token_ids == [10, 11, 12, 20]
    assert state.num_tokens == 4 and state.num_output_tokens == 1
    assert state.output_token_ids == [20] and not state.is_prefilling

    # 再 Decode 一步
    state.cache_length = 4
    assert not state.append_token(21, timestamp_ms=7.0)
    assert state.all_token_ids == [10, 11, 12, 20, 21]
    assert not state.is_prefilling

    # 抢占（recompute）：释放槽位与 KV 进度并置为 PREEMPTED，保留 all_token_ids 与历史时间
    # 戳
    state.mark_preempted()
    assert state.status is RequestStatus.PREEMPTED
    assert state.batch_slot_idx is None and state.cache_length == 0
    assert state.num_preemptions == 1
    assert state.all_token_ids == [10, 11, 12, 20, 21]
    assert state.admitted_ms == 2.0 and state.first_token_ms == 5.0
    assert state.token_times_ms == [5.0, 7.0]

    # 重新入场重算：即便 cache_length >= prompt_len，只要未达 num_tokens - 1 仍为
    # is_prefilling
    state.status = RequestStatus.RUNNING
    state.batch_slot_idx = 0
    state.cache_length = 3
    assert state.is_prefilling
    state.cache_length = 4  # 仅剩末位 1 Token（等价于 1-token Decode）
    assert not state.is_prefilling


def test_make_requests_broadcasts_budget_and_defaults_arrival():
    requests = make_requests([[1, 2], [3]], 5)
    assert [
        (r.request_idx, r.token_ids, r.max_new_tokens, r.arrival_ms) for r in requests
    ] == [
        (0, (1, 2), 5, 0.0),
        (1, (3,), 5, 0.0),
    ]
    requests = make_requests([[1, 2], [3]], [2, 4], [0.0, 7.5])
    assert [(r.max_new_tokens, r.arrival_ms) for r in requests] == [
        (2, 0.0),
        (4, 7.5),
    ]


def test_make_requests_rejects_length_mismatch_and_duplicates():
    with pytest.raises(ValueError, match="数量必须一致"):
        make_requests([[1], [2]], [1, 2, 3])
    with pytest.raises(ValueError, match="数量必须一致"):
        make_requests([[1], [2]], 1, [0.0])
    with pytest.raises(ValueError, match="不能为空"):
        validate_requests([])
    req = Request(0, (1,), 1)
    with pytest.raises(ValueError, match="唯一"):
        validate_requests([req, req])


def test_prepare_schedule_validates_and_returns_initial_clock():
    requests = make_requests([[1], [2], [3]], 2, [30.0, 10.0, 20.0])
    states, queue, clock_ms = prepare_schedule(requests, max_running_requests=2)
    assert len(states) == 3 and len(queue) == 3
    assert clock_ms == 10.0
    with pytest.raises(ValueError, match="max_running_requests"):
        prepare_schedule(requests, max_running_requests=0)
    with pytest.raises(ValueError, match="不能为空"):
        prepare_schedule([], max_running_requests=1)


def test_running_queue_process_step_output_prefers_eos_over_budget_and_tracks_timestamps():
    rq = RunningQueue(capacity=3)
    states = [RequestState(Request(i, (1,), 2)) for i in range(3)]
    rq.admit(states, clock_ms=0.0)

    # 产出第 1 批 token
    finished = rq.process_step_output([5, 5, 7], 1.0, eos_token_id=7, stop_on_eos=True)
    assert finished == [states[2]]
    assert states[2].finish_reason == "stop"
    rq.retire(finished)
    assert states[2].status is RequestStatus.FINISHED
    assert all(s.first_token_ms == 1.0 and s.token_times_ms == [1.0] for s in states)

    # 产出第 2 批 token（仅剩的前两项）
    finished = rq.process_step_output([5, 7], 2.0, eos_token_id=7, stop_on_eos=False)
    assert (
        finished == states[:2]
    )  # 预算（2 个 Token）耗尽；stop_on_eos=False 时 EOS 不触发 stop
    assert [s.finish_reason for s in states[:2]] == ["max_tokens", "max_tokens"]
    assert states[0].first_token_ms == 1.0 and states[0].completion_ms == 2.0
    rq.retire(finished)
    assert all(s.status is RequestStatus.FINISHED for s in states[:2])

    # 单请求 append_token 单元逻辑测试
    single = RequestState(Request(0, (1,), 2))
    assert not single.append_token(
        9, 10.0, eos_token_id=9, stop_on_eos=False
    )  # 仅产出第 1 个 token，未达预算
    assert single.append_token(
        9, 11.0, eos_token_id=9, stop_on_eos=False
    )  # 产出第 2 个 token，达到预算 2
    assert single.finish_reason == "max_tokens"
    single_eos = RequestState(Request(1, (1,), 10))
    assert single_eos.append_token(9, 10.0, eos_token_id=9, stop_on_eos=True)  # eos 停止
    assert single_eos.finish_reason == "stop"


def test_arrival_queue_pop_arrived_moves_all_ready_requests():
    queue = ArrivalQueue(make_states([10.0, 50.0, 10.0, 20.0]))
    arrived_0 = queue.pop_arrived(clock_ms=5.0)
    assert arrived_0 == []
    arrived_10 = queue.pop_arrived(clock_ms=10.0)
    assert indices(arrived_10) == [0, 2]
    arrived_30 = queue.pop_arrived(clock_ms=30.0)
    assert indices(arrived_30) == [3]
    assert len(queue) == 1
    assert queue.next_arrival_ms() == 50.0


def test_waiting_queue_fcfs_ordering_and_batch_pop():
    wq = WaitingQueue()
    assert len(wq) == 0 and not wq
    states = make_states([0.0, 0.0, 0.0])
    wq.extend(states)
    assert len(wq) == 3 and bool(wq)
    assert all(s.status is RequestStatus.WAITING for s in wq.requests)
    popped = wq.pop_batch(limit=2)
    assert indices(popped) == [0, 1]
    assert len(wq) == 1
    single = wq.pop_batch(limit=5)
    assert indices(single) == [2]
    assert not wq


def test_running_queue_lifecycle_and_batch_slot_management():
    rq = RunningQueue(capacity=3)
    assert rq.capacity == 3
    assert rq.num_free_batch_slots == 3
    assert rq.can_admit()
    with pytest.raises(ValueError, match="必须大于 0"):
        RunningQueue(capacity=0)

    states = make_states([0.0, 0.0, 0.0])
    admitted = rq.admit(states[:2], clock_ms=5.0)
    assert indices(admitted) == [0, 1]
    assert [s.batch_slot_idx for s in admitted] == [0, 1]
    assert all(s.status is RequestStatus.RUNNING for s in admitted)
    assert all(s.admitted_ms == 5.0 for s in admitted)
    assert rq.num_free_batch_slots == 1
    assert rq.free_batch_slots == (2,)

    # 尝试超量入场抛出异常
    with pytest.raises(ValueError, match="可用 batch slot 不足"):
        rq.admit(states, clock_ms=5.0)

    # 释放已结束请求
    rq.retire([states[0]])
    assert states[0].status is RequestStatus.FINISHED
    assert rq.num_free_batch_slots == 2
    assert rq.free_batch_slots == (0, 2)
    assert indices(rq.requests) == [1]


CONTINUOUS = BatchingMethod.CONTINUOUS


def test_scheduler_requires_resolved_max_running_requests():
    with pytest.raises(ValueError, match="max_running_requests"):
        IterationScheduler(
            SchedulerConfig(max_running_requests=None),
            CONTINUOUS,
            NULL_KV_CACHE_MANAGER,
        )


def test_scheduler_prefill_first_decisions():
    scheduler = IterationScheduler(
        SchedulerConfig(max_running_requests=2, batching_policy=PrefillFirstConfig()),
        CONTINUOUS,
        NULL_KV_CACHE_MANAGER,
    )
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
    scheduler.commit_step(out, [5, 5], clock_ms=0.5)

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
    scheduler = IterationScheduler(
        SchedulerConfig(max_running_requests=2, batching_policy=PrefillFirstConfig()),
        batching_method,
        NULL_KV_CACHE_MANAGER,
    )
    states = make_states([0.0, 0.0, 0.0])
    scheduler.add_requests(states[:1])
    first = scheduler.schedule(clock_ms=0.0)
    assert first is not None and first.phase is SchedulePhase.PREFILL
    scheduler.commit_step(first, [5], clock_ms=0.5)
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
    manager_1 = KVCacheManager(block_size=4, num_blocks=4)
    scheduler_1 = IterationScheduler(
        SchedulerConfig(max_running_requests=8, batching_policy=PrefillFirstConfig()),
        CONTINUOUS,
        manager_1,
    )
    scheduler_1.add_requests(make_states_with_prompt_lens([6, 6, 2]))
    out = scheduler_1.schedule(clock_ms=0.0)
    assert out is not None and item_indices(out) == [0]
    assert manager_1.num_used_blocks == 2
    assert len(scheduler_1.waiting_queue) == 2 and len(scheduler_1.running_queue) == 1

    # 2. Prompt 6/2/6 各需 2/1/2 块：前 2 个共 3 块恰好放下
    manager_2 = KVCacheManager(block_size=4, num_blocks=4)
    scheduler_2 = IterationScheduler(
        SchedulerConfig(max_running_requests=8, batching_policy=PrefillFirstConfig()),
        CONTINUOUS,
        manager_2,
    )
    scheduler_2.add_requests(make_states_with_prompt_lens([6, 2, 6]))
    out = scheduler_2.schedule(clock_ms=0.0)
    assert out is not None and item_indices(out) == [0, 1]
    assert manager_2.num_used_blocks == 3

    # 3. 空闲块被占用后不可入场，运行队列为空时空闲返回 None
    manager_3 = KVCacheManager(block_size=4, num_blocks=4)
    assert manager_3.allocate_slots(99, 12) is not None
    scheduler_3 = IterationScheduler(
        SchedulerConfig(max_running_requests=8, batching_policy=PrefillFirstConfig()),
        CONTINUOUS,
        manager_3,
    )
    scheduler_3.add_requests(make_states_with_prompt_lens([1]))
    assert scheduler_3.schedule(clock_ms=0.0) is None


def test_scheduler_commit_step_advances_cache_length_and_frees_paged_blocks():
    manager = KVCacheManager(block_size=4, num_blocks=6)
    scheduler = IterationScheduler(
        SchedulerConfig(max_running_requests=2, batching_policy=PrefillFirstConfig()),
        CONTINUOUS,
        manager,
    )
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
        [10, 11],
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
        decode_out, [12], clock_ms=2.0, eos_token_id=None, stop_on_eos=False
    )
    assert indices(finished_decode) == [0]
    assert states[0].cache_length == 5
    assert manager.num_used_blocks == 0
    assert not scheduler.has_unfinished_requests


def test_scheduler_prefill_first_has_no_decode_protection():
    scheduler = IterationScheduler(
        SchedulerConfig(max_running_requests=4, batching_policy=PrefillFirstConfig()),
        CONTINUOUS,
        NULL_KV_CACHE_MANAGER,
    )
    states = make_states_with_prompt_lens([3, 5, 9])
    scheduler.add_requests(states[:1])

    first = scheduler.schedule(clock_ms=0.0)
    assert first is not None and first.phase is SchedulePhase.PREFILL
    scheduler.commit_step(first, [5], clock_ms=0.5)
    scheduler.add_requests(states[1:])
    second = scheduler.schedule(clock_ms=1.0)
    assert second is not None and second.phase is SchedulePhase.PREFILL
    assert item_indices(second) == [1, 2]
    assert second.num_scheduled_tokens == 2 * 9


def test_scheduler_token_budget_decisions():
    """验证 token-budget 调度决策：padded token 预算、decode protection 与 oversize
    prefill。"""
    # prefill-first：free batch slot 内整批入场
    pf_scheduler = IterationScheduler(
        SchedulerConfig(max_running_requests=4, batching_policy=PrefillFirstConfig()),
        CONTINUOUS,
        NULL_KV_CACHE_MANAGER,
    )
    pf_scheduler.running_queue.admit(
        [RequestState(Request(99, (11, 12), 4), cache_length=2)], clock_ms=0.0
    )
    pf_scheduler.add_requests(make_states_with_prompt_lens([3, 5, 9]))
    decision = pf_scheduler.schedule(clock_ms=0.0)
    assert decision is not None and decision.phase is SchedulePhase.PREFILL
    assert item_indices(decision) == [0, 1, 2]
    assert not decision.is_oversize_prefill

    # token-budget=6：[3] 计 3 ≤ 6；[3, 5] 计 2 × 5 = 10 > 6，只取队头
    budgeted = IterationScheduler(
        SchedulerConfig(max_running_requests=4, batching_policy=TokenBudgetConfig(6)),
        CONTINUOUS,
        NULL_KV_CACHE_MANAGER,
    )
    budgeted.running_queue.admit(
        [RequestState(Request(99, (11, 12), 4), cache_length=2)], clock_ms=0.0
    )
    budgeted.add_requests(make_states_with_prompt_lens([3, 5, 9]))
    decision = budgeted.schedule(clock_ms=0.0)
    assert decision is not None and decision.phase is SchedulePhase.PREFILL
    assert item_indices(decision) == [0]
    assert decision.num_scheduled_tokens == 3
    assert not decision.is_oversize_prefill
    budgeted.commit_step(decision, [5], clock_ms=0.5)

    # 上一步是 PREFILL 且 RunningQueue 非空：decode protection 强制 DECODE
    decision = budgeted.schedule(clock_ms=1.0)
    assert decision is not None and decision.phase is SchedulePhase.DECODE
    assert decision.num_scheduled_tokens == len(budgeted.running_queue)
    assert not decision.is_oversize_prefill

    # 队头单独超预算：oversize prefill 独自执行，避免永久阻塞 FCFS 队列
    oversize = IterationScheduler(
        SchedulerConfig(max_running_requests=4, batching_policy=TokenBudgetConfig(6)),
        CONTINUOUS,
        NULL_KV_CACHE_MANAGER,
    )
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
    scheduler = IterationScheduler(
        SchedulerConfig(
            max_running_requests=capacity,
            batching_policy=TokenBudgetConfig(token_budget),
        ),
        CONTINUOUS,
        NULL_KV_CACHE_MANAGER,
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
    manager = KVCacheManager(block_size=4, num_blocks=4)
    scheduler = IterationScheduler(
        SchedulerConfig(max_running_requests=4, batching_policy=TokenBudgetConfig(8)),
        CONTINUOUS,
        manager,
    )
    scheduler.add_requests(make_states_with_prompt_lens([4, 4, 4]))
    out = scheduler.schedule(clock_ms=0.0)
    assert out is not None and item_indices(out) == [0, 1]


def test_scheduler_token_budget_decode_protection_lifecycle():
    # 预算 2：每次 Prefill 只放 1 个 2-token 请求
    scheduler = IterationScheduler(
        SchedulerConfig(max_running_requests=2, batching_policy=TokenBudgetConfig(2)),
        CONTINUOUS,
        NULL_KV_CACHE_MANAGER,
    )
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
    manager: BaseKVCacheManager = NULL_KV_CACHE_MANAGER,
) -> IterationScheduler:
    return IterationScheduler(
        SchedulerConfig(
            max_running_requests=capacity,
            batching_policy=ChunkedPrefillConfig(token_budget),
        ),
        CONTINUOUS,
        manager,
    )


def chunk_ranges(out: SchedulerOutput) -> list[tuple[int, int, int]]:
    return [
        (item.state.request.request_idx, item.start, item.end)
        for item in prefill_items(out)
    ]


def step(scheduler: IterationScheduler, clock_ms: float) -> SchedulerOutput:
    """调度一步并以占位 Token 推进状态（chunked / ragged 中间 chunk 不产出 Token）。"""
    out = scheduler.schedule(clock_ms)
    assert out is not None
    num_tokens = sum(item.should_sample for item in out.scheduled_items)
    scheduler.commit_step(
        out, [7] * num_tokens, clock_ms, eos_token_id=None, stop_on_eos=False
    )
    return out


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
        assert all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))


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
    scheduler.commit_step(last, [9], 3.0, eos_token_id=None, stop_on_eos=False)
    assert (
        not states[0].is_prefilling
        and states[0].output_token_ids == [9]
        and states[0].first_token_ms == 3.0
    )
    assert (
        states[0].cache_length == 5
    )  # 首个 Token 的 K/V 由下一步 Decode 写入，cache_length 仍为 prompt_len


def test_chunked_prefill_allocates_blocks_per_chunk():
    manager = KVCacheManager(block_size=4, num_blocks=8)
    scheduler = chunked_scheduler(token_budget=6, capacity=2, manager=manager)
    scheduler.add_requests(make_states_with_prompt_lens([10]))

    step(scheduler, 0.0)  # [0, 6)：2 块
    assert manager.num_used_blocks == 2
    step(scheduler, 1.0)  # [6, 10)：累计 10 Token -> 3 块
    assert manager.num_used_blocks == 3
    assert len(manager.block_table(0)) == 3


def test_chunked_prefill_admission_reserves_blocks_of_in_flight_prompts():
    """在途请求尚未写入的 Prompt 块先行预留：新请求不能抢占，否则两个半截 Prefill 互相等块
    而卡死。"""
    manager = KVCacheManager(block_size=4, num_blocks=6)  # 5 个可分配块
    scheduler = chunked_scheduler(token_budget=4, capacity=4, manager=manager)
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
    manager = KVCacheManager(block_size=4, num_blocks=4)  # 3 个可分配块
    scheduler = chunked_scheduler(token_budget=4, capacity=2, manager=manager)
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


# ---------------------------------------------------------------------------
# ragged-batch：统一 Token-Budget 范式（P+D 混批、零 Padding 计费）
# ---------------------------------------------------------------------------


def ragged_scheduler(
    token_budget: int,
    capacity: int,
    manager: BaseKVCacheManager = NULL_KV_CACHE_MANAGER,
) -> IterationScheduler:
    return IterationScheduler(
        SchedulerConfig(
            max_running_requests=capacity,
            batching_policy=RaggedBatchConfig(token_budget),
        ),
        CONTINUOUS,
        manager,
    )


def test_ragged_batch_config_validation_and_str():
    with pytest.raises(ValueError, match="token_budget"):
        RaggedBatchConfig(0)
    assert str(RaggedBatchConfig(64)) == "ragged-batch(token_budget=64)"


def test_ragged_batch_greedy_fcfs_fill_and_mixed_prefill_decode():
    """统一 Token-Budget 调度：零 Padding 按真实 Token 贪心填充，并把在途 Decode 与
    prefill chunk 放进同一步 MIXED。"""
    scheduler = ragged_scheduler(token_budget=12, capacity=4)
    scheduler.add_requests(make_states_with_prompt_lens([10, 10, 3]))

    # 步 1（PREFILL）：贪心 FCFS -> 请求 0 [0,10) 直接写满，剩余 2 Token 给请求 1 [0,2)；
    # 请求 2 不提前入场
    first = step(scheduler, 0.0)
    assert first.phase is SchedulePhase.PREFILL
    assert decode_indices(first) == []
    assert chunk_ranges(first) == [(0, 0, 10), (1, 0, 2)]
    assert first.num_scheduled_tokens == 12
    assert first.num_prefill_tokens == 12
    assert not first.is_oversize_prefill
    assert len(scheduler.waiting_queue) == 1 and len(scheduler.running_queue) == 2

    # 步 2（MIXED）：先保障请求 0 Decode（1 Token），剩余 11 Token -> 请求 1 [2,10)（8
    # Token）+ 请求 2 [0,3)（3 Token）
    second = step(scheduler, 1.0)
    assert second.phase is SchedulePhase.MIXED
    assert decode_indices(second) == [0]
    assert chunk_ranges(second) == [(1, 2, 10), (2, 0, 3)]
    assert item_indices(second) == [0, 1, 2]
    assert second.num_scheduled_tokens == 1 + 8 + 3
    assert second.num_prefill_tokens == 8 + 3
    assert len(scheduler.waiting_queue) == 0 and len(scheduler.running_queue) == 3

    # 步 3（DECODE）：全部请求均已写满 Prompt，退化为纯 DECODE
    third = step(scheduler, 2.0)
    assert third.phase is SchedulePhase.DECODE
    assert decode_indices(third) == [0, 1, 2]
    assert prefill_items(third) == []
    assert third.num_scheduled_tokens == 3
    assert third.num_prefill_tokens == 0


def test_ragged_batch_never_stalls_decoding_requests_during_long_prefill():
    """Decode-first 零停顿：长 Prompt 占满多步时，已进入 Decode 的请求每一步都推进 1
    Token，从不阻塞。"""
    scheduler = ragged_scheduler(token_budget=6, capacity=2)
    states = [
        RequestState(Request(0, tuple(range(1, 21)), 3)),  # 20-token 长 Prompt
        RequestState(Request(1, (101, 102), 5)),  # 2-token 短 Prompt
    ]
    scheduler.add_requests([states[1]])
    first = step(scheduler, 0.0)
    assert first.phase is SchedulePhase.PREFILL and chunk_ranges(first) == [(1, 0, 2)]

    # 请求 1 已进入 Decode，此时长请求 0 到达：随后 4 步均为 MIXED，每步请求 1 稳定 Decode
    # 1 Token + 请求 0 推进 5 Token
    scheduler.add_requests([states[0]])
    for step_idx in range(4):
        out = step(scheduler, float(step_idx + 1))
        assert out.phase is SchedulePhase.MIXED
        assert decode_indices(out) == [1]
        assert chunk_ranges(out) == [(0, step_idx * 5, (step_idx + 1) * 5)]
        assert out.num_scheduled_tokens == 6
    assert (
        states[1].status is RequestStatus.FINISHED
    )  # 5 个生成 Token（1 + 4 步）恰好全部完成


def test_ragged_batch_liveness_at_minimal_budget_and_exact_prompt_coverage():
    """极限预算 token_budget == max_running_requests 时保证无活锁，每步严守硬预算且每条
    Prompt 恰好覆盖一次。"""
    prompt_lens = [17, 3, 9, 1, 25, 6, 12]
    capacity = 4
    budget = capacity  # 最小合法预算
    scheduler = ragged_scheduler(token_budget=budget, capacity=capacity)
    states = make_states_with_prompt_lens(prompt_lens)
    scheduler.add_requests(states)

    covered: dict[int, list[tuple[int, int]]] = {i: [] for i in range(len(prompt_lens))}
    saw_mixed = False
    for clock_ms in range(400):
        if not scheduler.has_unfinished_requests:
            break
        out = step(scheduler, float(clock_ms))
        chunks = prefill_items(out)
        decodes = decode_indices(out)
        assert out.num_scheduled_tokens <= budget
        assert out.num_scheduled_tokens == len(decodes) + sum(
            c.num_scheduled_tokens for c in chunks
        )
        assert not out.is_oversize_prefill
        assert item_indices(out) == [
            *decodes,
            *(c.state.request.request_idx for c in chunks),
        ]
        if out.phase is SchedulePhase.MIXED:
            saw_mixed = True
        for chunk in chunks:
            covered[chunk.state.request.request_idx].append((chunk.start, chunk.end))
    assert not scheduler.has_unfinished_requests
    assert saw_mixed
    for request_idx, ranges in covered.items():
        assert ranges[0][0] == 0 and ranges[-1][1] == prompt_lens[request_idx]
        assert all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))


def test_ragged_batch_reserves_decode_boundary_blocks_before_admitting_waiting():
    """混批接纳必须先扣除同步 Decode 跨块边界所需的物理块，避免新请求抢占同步 Decode 的最
    后一块。"""
    # block_size=4, num_blocks=5 (4 个可分配块)：
    # 请求 0（prompt=4, max_new=3）在首步后 cache_length=4（占 1 块，剩 3 块）；
    # 第 2 步请求 0 Decode 将从 4->5 跨越块边界（需要 1 新块），剩余仅 2 块，故需要 3 块的
    # 请求 1（prompt=12）不可入场。
    manager = KVCacheManager(block_size=4, num_blocks=5)
    scheduler = ragged_scheduler(token_budget=8, capacity=2, manager=manager)
    states = [
        RequestState(Request(0, (1, 2, 3, 4), 3)),
        RequestState(Request(1, tuple(range(10, 22)), 2)),
    ]
    scheduler.add_requests([states[0]])
    first = step(scheduler, 0.0)
    assert first.phase is SchedulePhase.PREFILL and manager.num_used_blocks == 1

    scheduler.add_requests([states[1]])
    second = step(scheduler, 1.0)
    # 请求 0 安全跨越块边界分配第 2 块，请求 1 留在 WaitingQueue 等待，不崩溃
    assert second.phase is SchedulePhase.DECODE
    assert decode_indices(second) == [0]
    assert manager.num_used_blocks == 2
    assert len(scheduler.waiting_queue) == 1


def test_ragged_batch_prefix_caching_skips_hit_tokens_and_touches_before_allocating():
    """ragged-batch 与 prefix caching 正交组合：命中块不扣 token budget，且在
    Decode+Prefill 分配新块前先引用防淘汰。"""
    manager = KVCacheManager(block_size=4, num_blocks=6, is_prefix_caching_enabled=True)
    scheduler = ragged_scheduler(token_budget=6, capacity=2, manager=manager)
    shared = (1, 2, 3, 4, 5, 6, 7, 8)  # 2 个满块 = 8 Token

    req0 = RequestState(Request(0, (*shared, 9), 1))
    scheduler.add_requests([req0])
    step(scheduler, 0.0)  # chunk [0, 6)
    step(scheduler, 1.0)  # chunk [6, 9) -> 写满并完成，A0 / A1 登记为 Free/Cached
    assert not scheduler.running_queue and manager.num_used_blocks == 0

    # 请求 1 入场并进入 Decode；随后请求 2（共享 8 Token 前缀，仅剩 2 Token）到达，与请求
    # 1 混批执行
    req1 = RequestState(Request(1, (20, 21, 22, 23), 3))
    req2 = RequestState(Request(2, (*shared, 99, 100), 2))
    scheduler.add_requests([req1])
    step(scheduler, 2.0)  # req1 写满进入 Decode

    scheduler.add_requests([req2])
    mixed = step(scheduler, 3.0)
    assert mixed.phase is SchedulePhase.MIXED
    assert decode_indices(mixed) == [1]
    assert chunk_ranges(mixed) == [(2, 8, 10)]  # 命中 8 Token 跳过，仅计 2 Token
    assert mixed.num_scheduled_tokens == 1 + 2
    assert mixed.num_prefill_tokens == 2
    assert req2.prefix_cache_hit_tokens == 8


# ---------------------------------------------------------------------------
# recompute Preemption：物理块耗尽驱逐尾部 Victim、防活锁、重算恢复与前缀缓存复用
# ---------------------------------------------------------------------------


def test_preemption_evicts_tail_decode_victim_prepends_waiting_and_blocks_same_step_admission():
    """Decode 跨块耗尽物理块：驱逐最新入场 Victim 回 WaitingQueue 队首，同一步禁止新入场，
    释放块后优先恢复重算。"""
    # block_size=4, num_blocks=4 -> 3 个可分配块；2 条并发请求均需峰值 2 块（总需求 4 >
    # 3）
    manager = KVCacheManager(block_size=4, num_blocks=4)
    scheduler = IterationScheduler(
        SchedulerConfig(max_running_requests=2, batching_policy=PrefillFirstConfig()),
        CONTINUOUS,
        manager,
    )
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
    assert second.retired_batch_slots == (1,)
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


def test_preemption_ragged_batch_evicts_in_flight_prefill_before_decode_and_skips_step_c():
    """ragged-batch 下 Decode 缺块时优先驱逐在途 Prefill 尾部，且同一步跳过 Step C 禁止新
    入场。"""
    manager = KVCacheManager(block_size=4, num_blocks=4)  # 3 个可分配块
    scheduler = ragged_scheduler(token_budget=6, capacity=3, manager=manager)
    states = [
        RequestState(Request(0, (1, 2, 3, 4), 4)),  # 占 1 块 -> Decode 跨 2 块
        RequestState(Request(1, (10, 11, 12, 13, 14, 15, 16, 17), 2)),  # 8 Token = 2 块
        RequestState(Request(2, (20, 21), 2)),
    ]
    scheduler.add_requests(states[:2])
    # 步 1：Req 0 [0,4) 占 1 块写满，Req 1 [0,2) 占 1 块在途，剩 1 块
    step(scheduler, 0.0)
    # 外部再加一个等待请求 Req 2；步 2 Req 0 Decode 占第 2 块（剩 0 块），Req 1 推 [2,7)
    # 跨第 2 块 -> 物理块不足，
    # 驱逐 Req 1 自身，且步 2 禁止 Req 2 入场
    scheduler.add_requests([states[2]])
    second = step(scheduler, 1.0)
    assert second.preempted_request_ids == (1,)
    assert item_indices(second) == [0]  # Req 2 不得在发生抢占的同一步趁虚入场
    assert indices(scheduler.waiting_queue.requests) == [1, 2]

    for clock_ms in range(2, 30):
        if not scheduler.has_unfinished_requests:
            break
        step(scheduler, float(clock_ms))
    assert not scheduler.has_unfinished_requests and manager.num_used_blocks == 0
    # Req 1 仅在步 1 算过 [0, 2) 就被抢占，恢复算完 8 Token 时仅前 2 Token 属重算，[2, 8)
    # 未曾算过不得计入
    assert states[1].num_recomputed_tokens == 2


def test_preemption_single_request_exceeding_pool_raises_loudly():
    """单请求所需物理块超出整个池上限时直接抛错，避免自我抢占死循环。"""
    manager = KVCacheManager(block_size=4, num_blocks=2)  # 仅 1 个可分配块（4 Token）
    scheduler = ragged_scheduler(token_budget=4, capacity=2, manager=manager)
    scheduler.add_requests([RequestState(Request(0, (1, 2, 3, 4), 4))])

    step(scheduler, 0.0)  # Prompt 4 Token 占满唯一的块
    with pytest.raises(RuntimeError, match="单请求所需 Paged KV Cache 物理块超出"):
        scheduler.schedule(1.0)


def test_preemption_recompute_reuses_prefix_cache_without_double_counting_prompt_stats():
    """抢占释放的满块若未被淘汰，恢复重算时命中 prefix caching 跳过对应 Token，且不重复计
    入初始 Prompt 统计。"""
    manager = KVCacheManager(
        block_size=4, num_blocks=4, is_prefix_caching_enabled=True
    )  # 3 个可分配块
    scheduler = ragged_scheduler(token_budget=8, capacity=2, manager=manager)
    states = [
        RequestState(Request(0, (1, 2, 3, 4), 2)),  # 峰值 5 Token = 2 块
        RequestState(Request(1, (10, 11, 12, 13), 3)),  # 峰值 6 Token = 2 块
    ]
    scheduler.add_requests(states)

    # 步 1：Req 0 [0,4) 与 Req 1 [0,4) 各占 1 块并登记为 cached block
    step(scheduler, 0.0)
    assert manager.block_pool.num_cached_blocks == 2
    # 步 2：Req 0 跨第 2 块（用尽 3 块），Req 1 缺块被抢占 -> 其满块 (10,11,12,13) 留在
    # free block queue 尾部
    second = step(scheduler, 1.0)
    assert second.preempted_request_ids == (1,)
    assert states[0].status is RequestStatus.FINISHED  # Req 0 预算 2 完成释放 2 块

    # 步 3：Req 1 恢复重算，all_token_ids 长度为 5（4 Prompt + 1 已生成）-> 命中前 4 Token
    # 的 cached block，
    # 仅计算从未算过的末位第 5 个 Token（start=4），故真实重算 Token 数为 0
    third = step(scheduler, 2.0)
    recompute_items = prefill_items(third)
    assert len(recompute_items) == 1
    assert third.num_recomputed_tokens == 0 and third.admitted_request_ids == ()
    assert states[1].num_recomputed_tokens == 0
    assert recompute_items[0].start == 4 and recompute_items[0].num_scheduled_tokens == 1
    assert manager.stats.prefix_cache_prompt_tokens == 8  # 仅计入 Req 0 与 Req 1 首次入场
    assert manager.stats.prefix_cache_hit_tokens == 0  # 初始入场均无共享前缀
