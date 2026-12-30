"""ArrivalQueue（FCFS 到达队列）、调度策略、record_tokens 与请求规格校验的单元测试（纯
Python，无需模型）。"""

from collections.abc import Sequence
from itertools import pairwise

import pytest

from mini_infra.config import (
    BatchingMethod,
    ChunkedPrefillConfig,
    EngineConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    TokenBudgetConfig,
)
from mini_infra.core import (
    ArrivalQueue,
    BaseIterationScheduler,
    IterationScheduler,
    KVCacheManager,
    Request,
    RequestState,
    RequestStatus,
    RunningQueue,
    ScheduledRequest,
    SchedulePhase,
    SchedulerOutput,
    WaitingQueue,
    make_requests,
    prepare_schedule,
    validate_requests,
)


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


def chunk_ranges(out: SchedulerOutput) -> list[tuple[int, int, int]]:
    return [
        (item.state.request.request_idx, item.start, item.end)
        for item in prefill_items(out)
    ]


def step(scheduler: BaseIterationScheduler, clock_ms: float) -> SchedulerOutput:
    """调度一步并以占位 Token 推进状态（ragged 中间 chunk 不产出 Token）。"""
    out = scheduler.schedule(clock_ms)
    assert out is not None
    num_tokens = sum(item.should_sample for item in out.scheduled_items)
    scheduler.commit_step(
        out, [(7,)] * num_tokens, clock_ms, eos_token_id=None, stop_on_eos=False
    )
    return out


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
    ("kwargs", "match"),
    [
        (
            {"request_idx": -1, "token_ids": (1,), "max_new_tokens": 1},
            "request_idx 不能为负数",
        ),
        (
            {"request_idx": 0, "token_ids": (), "max_new_tokens": 1},
            "Prompt Token 不能为空",
        ),
        (
            {"request_idx": 0, "token_ids": (1,), "max_new_tokens": 0},
            "max_new_tokens 必须大于 0",
        ),
        (
            {
                "request_idx": 0,
                "token_ids": (1,),
                "max_new_tokens": 1,
                "arrival_ms": -1.0,
            },
            "arrival_ms 不能小于 0",
        ),
    ],
)
def test_request_rejects_invalid_fields(kwargs, match):
    with pytest.raises(ValueError, match=match):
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


def test_commit_step_prefers_eos_over_budget_and_tracks_timestamps():
    scheduler = ragged_scheduler(token_budget=8, capacity=3)
    states = [RequestState(Request(i, (1,), 2)) for i in range(3)]
    scheduler.add_requests(states)

    # 产出第 1 批 token（req 2 命中 EOS 提前结束）
    out0 = scheduler.schedule(clock_ms=0.0)
    assert out0 is not None
    finished = scheduler.commit_step(
        out0, [(5,), (5,), (7,)], 1.0, eos_token_id=7, stop_on_eos=True
    )
    assert finished == [states[2]]
    assert states[2].finish_reason == "stop"
    assert states[2].status is RequestStatus.FINISHED
    assert all(s.first_token_ms == 1.0 and s.token_times_ms == [1.0] for s in states)

    # 产出第 2 批 token（仅剩的前两项）
    out1 = scheduler.schedule(clock_ms=1.0)
    assert out1 is not None
    finished = scheduler.commit_step(
        out1, [(5,), (7,)], 2.0, eos_token_id=7, stop_on_eos=False
    )
    assert (
        finished == states[:2]
    )  # 预算（2 个 Token）耗尽；stop_on_eos=False 时 EOS 不触发 stop
    assert [s.finish_reason for s in states[:2]] == ["max_tokens", "max_tokens"]
    assert states[0].first_token_ms == 1.0 and states[0].completion_ms == 2.0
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


def test_scheduler_requires_positive_max_running_requests():
    cfg = EngineConfig(
        PagedCacheConfig(),
        batching_method=CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=None, batching_policy=RaggedBatchConfig(4)
        ),
    )
    # 静态配置 max_running_requests=None 时，运行期并发容量经独立参数传入，不污染原配置
    scheduler = IterationScheduler(cfg, 2, num_blocks=16)
    assert scheduler.running_queue.capacity == 2
    assert isinstance(scheduler.kv_cache_manager, KVCacheManager)
    assert cfg.scheduler_config.max_running_requests is None

    with pytest.raises(ValueError, match="max_running_requests"):
        IterationScheduler(cfg, 0, num_blocks=16)
    with pytest.raises(ValueError, match="num_blocks"):
        IterationScheduler(cfg, 2, num_blocks=1)


@pytest.mark.parametrize(
    "policy",
    [PrefillFirstConfig(), TokenBudgetConfig(8), ChunkedPrefillConfig(8)],
    ids=["prefill-first", "token-budget", "chunked-prefill"],
)
def test_iteration_scheduler_rejects_phase_exclusive_policies(policy):
    with pytest.raises(TypeError, match="RaggedBatchConfig"):
        IterationScheduler(
            EngineConfig(
                PagedCacheConfig(),
                batching_method=CONTINUOUS,
                scheduler_config=SchedulerConfig(
                    max_running_requests=2, batching_policy=policy
                ),
            ),
            2,
            num_blocks=16,
        )


def test_iteration_scheduler_max_step_tokens_equals_token_budget():
    scheduler = ragged_scheduler(token_budget=32, capacity=4)
    assert scheduler.max_step_tokens(num_blocks=64, block_size=16) == 32


# ---------------------------------------------------------------------------
# ragged-batch：统一 Token-Budget 范式（P+D 混批、零 Padding 计费）
# ---------------------------------------------------------------------------


def ragged_scheduler(
    token_budget: int,
    capacity: int,
    *,
    block_size: int = 16,
    num_blocks: int = 1024,
    is_prefix_caching_enabled: bool = False,
) -> IterationScheduler:
    return IterationScheduler(
        EngineConfig(
            PagedCacheConfig(
                block_size=block_size,
                is_prefix_caching_enabled=is_prefix_caching_enabled,
            ),
            batching_method=CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=capacity,
                batching_policy=RaggedBatchConfig(token_budget),
            ),
        ),
        capacity,
        num_blocks,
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
        assert all(left[1] == right[0] for left, right in pairwise(ranges))


def test_ragged_batch_reserves_decode_boundary_blocks_before_admitting_waiting():
    """混批接纳必须先扣除同步 Decode 跨块边界所需的物理块，避免新请求抢占同步 Decode 的最
    后一块。"""
    # block_size=4, num_blocks=5 (4 个可分配块)：
    # 请求 0（prompt=4, max_new=3）在首步后 cache_length=4（占 1 块，剩 3 块）；
    # 第 2 步请求 0 Decode 将从 4->5 跨越块边界（需要 1 新块），剩余仅 2 块，故需要 3 块的
    # 请求 1（prompt=12）不可入场。
    scheduler = ragged_scheduler(token_budget=8, capacity=2, block_size=4, num_blocks=5)
    manager = scheduler.kv_cache_manager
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
    scheduler = ragged_scheduler(
        token_budget=6,
        capacity=2,
        block_size=4,
        num_blocks=6,
        is_prefix_caching_enabled=True,
    )
    manager = scheduler.kv_cache_manager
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
    assert req2.initial_prefix_cache_hit_tokens == 8


# ---------------------------------------------------------------------------
# recompute Preemption：物理块耗尽驱逐尾部 Victim、防活锁、重算恢复与前缀缓存复用
# ---------------------------------------------------------------------------


def test_preemption_ragged_batch_evicts_in_flight_prefill_before_decode_and_skips_step_c():
    """ragged-batch 下 Decode 缺块时优先驱逐在途 Prefill 尾部，且同一步跳过 Step C 禁止新
    入场。"""
    scheduler = ragged_scheduler(
        token_budget=6, capacity=3, block_size=4, num_blocks=4
    )  # 3 个可分配块
    manager = scheduler.kv_cache_manager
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
    scheduler = ragged_scheduler(
        token_budget=4, capacity=2, block_size=4, num_blocks=2
    )  # 仅 1 个可分配块（4 Token）
    scheduler.add_requests([RequestState(Request(0, (1, 2, 3, 4), 4))])

    step(scheduler, 0.0)  # Prompt 4 Token 占满唯一的块
    with pytest.raises(RuntimeError, match="单请求所需 Paged KV Cache 物理块超出"):
        scheduler.schedule(1.0)


def test_preemption_recompute_reuses_prefix_cache_without_double_counting_prompt_stats():
    """抢占释放的满块若未被淘汰，恢复重算时命中 prefix caching 跳过对应 Token，且不重复计
    入初始 Prompt 统计。"""
    scheduler = ragged_scheduler(
        token_budget=8,
        capacity=2,
        block_size=4,
        num_blocks=4,
        is_prefix_caching_enabled=True,
    )  # 3 个可分配块
    manager = scheduler.kv_cache_manager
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
    assert (
        manager.stats.prefix_cache_queried_tokens == 8
    )  # 仅计入 Req 0 与 Req 1 首次入场
    assert manager.stats.initial_prefix_cache_hit_tokens == 0  # 初始入场均无共享前缀
