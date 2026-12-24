"""Paged KV Cache Continuous Batching 的端到端正确性测试（CPU，tiny 模型，float32，贪心解
码）。

核心判据与 test_continuous.py 一致：每个请求的输出 Token 必须与该请求单独串行 generate 逐
位一致，
并与 Dense batch slot 路径逐位一致；此外校验 physical block pool 的生命周期不变量。
"""

import pytest

from mini_infra.core import (
    ChunkedPrefillConfig,
    DenseCacheConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulePhase,
    SchedulerConfig,
    TokenBudgetConfig,
    infer_num_blocks_in_pool,
    make_requests,
)
from mini_infra.engine import (
    BatchingMethod,
    EngineConfig,
    run_scheduler,
)
from mini_infra.entrypoints import GenerationOptions, generate
from mini_infra.worker import WorkerResourcePool

KV_CONFIG = EngineConfig(DenseCacheConfig())
PAGED_CONFIG = EngineConfig(
    PagedCacheConfig(block_size=4), batching_method=BatchingMethod.CONTINUOUS
)


@pytest.fixture(scope="module")
def resource_pool():
    with WorkerResourcePool() as pool:
        yield pool


@pytest.fixture
def model(diverse_model_config, resource_pool):
    return diverse_model_config, resource_pool


def make_prompts(lengths: list[int]) -> list[list[int]]:
    return [
        [(i * 7 + j * 3) % 90 + 1 for j in range(length)]
        for i, length in enumerate(lengths)
    ]


def serial_outputs(
    model, prompts, budgets, eos_token_id=-1, stop_on_eos=False
) -> list[list[int]]:
    model_config, pool = model
    opts = GenerationOptions(eos_token_id=eos_token_id, stop_on_eos=stop_on_eos)
    return [
        generate(
            KV_CONFIG,
            model_config,
            "cpu",
            [prompt],
            budget,
            options=opts,
            resource_pool=pool,
        )
        .sequences[0]
        .token_ids
        for prompt, budget in zip(prompts, budgets)
    ]


def run_paged(
    model,
    requests,
    capacity,
    eos=-1,
    stop_on_eos=False,
    token_budget=None,
    chunked=False,
    ragged=False,
    **config,
):
    model_config, pool = model
    if token_budget is None:
        policy = PrefillFirstConfig()
    elif ragged:
        policy = RaggedBatchConfig(token_budget)
    else:
        policy = (
            ChunkedPrefillConfig(token_budget)
            if chunked
            else TokenBudgetConfig(token_budget)
        )
    return run_scheduler(
        EngineConfig(
            PagedCacheConfig(**config),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=capacity, batching_policy=policy
            ),
        ),
        model_config,
        "cpu",
        requests,
        eos,
        stop_on_eos=stop_on_eos,
        resource_pool=pool,
    )


CASES = {
    "mixed_budgets": ([4, 9, 6, 3, 7], [2, 6, 3, 5, 1], [0.0] * 5, 2),
    "staggered": ([5, 5, 5, 5], [4, 6, 4, 6], [0.0, 1.0, 2.0, 5000.0], 3),
    "longer_prompt_joins_late": (
        [3, 12, 6],
        [8, 4, 3],
        [0.0, 0.0001, 0.0002],
        2,
    ),
    "budget_one": ([4, 6, 5], [1, 1, 3], [0.0, 0.0, 0.0], 3),
    "capacity_not_binding": ([4, 7], [5, 3], [0.0, 0.0], 8),
    "single_request": ([6], [5], [0.0], 1),
}


@pytest.mark.parametrize("block_size", [1, 3, 4, 16])
@pytest.mark.parametrize("case", list(CASES))
def test_outputs_match_serial_generate_and_dense(model, case, block_size):
    model_config, pool = model
    lengths, budgets, arrivals, capacity = CASES[case]
    prompts = make_prompts(lengths)
    requests = make_requests(prompts, budgets, arrivals)

    paged = run_paged(model, requests, capacity, block_size=block_size)
    dense = run_scheduler(
        EngineConfig(
            DenseCacheConfig(),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(max_running_requests=capacity),
        ),
        model_config,
        "cpu",
        requests,
        -1,
        stop_on_eos=False,
        resource_pool=pool,
    )

    assert isinstance(paged.kv_cache_config, PagedCacheConfig) and isinstance(
        dense.kv_cache_config, DenseCacheConfig
    )
    assert [s.token_ids for s in paged.sequences] == serial_outputs(
        model, prompts, budgets
    )
    assert [s.token_ids for s in paged.sequences] == [
        s.token_ids for s in dense.sequences
    ]
    assert [s.output_len for s in paged.sequences] == budgets
    assert all(s.finish_reason == "max_tokens" for s in paged.sequences)


def test_eos_stops_request_and_releases_its_blocks(model):
    prompts = make_prompts([4, 6, 5])
    budgets = [8, 8, 8]
    eos = serial_outputs(model, prompts, budgets)[0][2]
    requests = make_requests(prompts, budgets)

    result = run_paged(model, requests, 2, eos, stop_on_eos=True, block_size=4)

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, budgets, eos, stop_on_eos=True
    )
    assert result.sequences[0].finish_reason == "stop"


def test_timeline_and_event_invariants(model):
    lengths, budgets, arrivals, capacity = CASES["mixed_budgets"]
    requests = make_requests(make_prompts(lengths), budgets, arrivals)

    result = run_paged(model, requests, capacity, block_size=4)
    decode_events = [e for e in result.events if e.phase is SchedulePhase.DECODE]

    for request, budget in zip(result.request_metrics, budgets):
        assert (
            request.arrival_ms
            <= request.admitted_ms
            <= request.first_token_ms
            <= request.completion_ms
        )
        assert request.num_output_tokens == budget == len(request.token_times_ms)
    assert sum(e.num_generated_tokens for e in result.events) == sum(budgets)
    assert sorted(i for e in result.events for i in e.admitted_request_ids) == list(
        range(len(requests))
    )
    assert sorted(i for e in result.events for i in e.finished_request_ids) == list(
        range(len(requests))
    )
    # Paged Decode 只执行活跃请求：无 Padding 行，slot_utilization 恒为 1
    assert all(e.physical_batch_size == e.num_active_requests for e in decode_events)
    assert result.batch_info.slot_utilization == pytest.approx(1.0)
    assert result.schedule_metrics.busy_ms == pytest.approx(
        sum(e.step_ms for e in result.events)
    )
    assert result.memory.kv_cache.peak_live_kv_cache_mb > 0


def test_live_kv_bytes_track_used_blocks_and_stay_within_pool(model):
    model_config, pool = model
    block_size = 4
    requests = make_requests(make_prompts([5, 5]), [6, 6], [0.0, 0.0])
    config = pool.acquire_model(model_config, "cpu").config
    block_bytes = (
        2
        * config.num_hidden_layers
        * block_size
        * config.num_key_value_heads
        * config.head_dim
        * 4
    )

    result = run_paged(model, requests, 2, block_size=block_size)

    assert all(e.live_kv_cache_bytes % block_bytes == 0 for e in result.events)
    pool_blocks = infer_num_blocks_in_pool(requests, 2, block_size)
    assert (
        max(e.live_kv_cache_bytes for e in result.events)
        <= (pool_blocks - 1) * block_bytes
    )
    # 两个请求各 10 个 Token（5 + 6 - 1）-> 各 3 块；同时在池的峰值为 6 块
    assert max(e.live_kv_cache_bytes for e in result.events) == 6 * block_bytes


def test_small_pool_gates_admission_and_still_matches_serial(model):
    """physical block pool 小于「全并发」所需：入场受限于空闲块，请求排队等待块被归还，输
    出仍与串行一致。"""
    prompts = make_prompts([6, 6, 6])
    budgets = [3, 3, 3]
    requests = make_requests(prompts, budgets)
    # 块大小 4：每个请求峰值 8 Token = 2 块；池 = 1 个 null block + 4 块，只够 2 个请求并
    # 发（并发上限 3）
    result = run_paged(model, requests, 3, block_size=4, num_blocks=5)

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, budgets
    )
    prefill_events = [e for e in result.events if e.phase is SchedulePhase.PREFILL]
    assert [e.admitted_request_ids for e in prefill_events] == [(0, 1), (2,)]
    assert (
        result.request_metrics[2].admitted_ms >= result.request_metrics[0].completion_ms
    )


def test_paged_prefill_first_event_trajectories(model):
    """锁定 Paged prefill-first 基线在混合预算、小块池准入限流与 EOS 提前退场下的完整事件
    轨迹。"""

    def event_trace(events):
        return [(e.phase, e.admitted_request_ids, e.finished_request_ids) for e in events]

    # 1. 混合预算
    lengths, budgets, arrivals, capacity = CASES["mixed_budgets"]
    res_mixed = run_paged(
        model,
        make_requests(make_prompts(lengths), budgets, arrivals),
        capacity,
        block_size=4,
    )
    assert event_trace(res_mixed.events) == [
        (SchedulePhase.PREFILL, (0, 1), ()),
        (SchedulePhase.DECODE, (), (0,)),
        (SchedulePhase.PREFILL, (2,), ()),
        (SchedulePhase.DECODE, (), ()),
        (SchedulePhase.DECODE, (), (2,)),
        (SchedulePhase.PREFILL, (3,), ()),
        (SchedulePhase.DECODE, (), ()),
        (SchedulePhase.DECODE, (), (1,)),
        (SchedulePhase.PREFILL, (4,), (4,)),
        (SchedulePhase.DECODE, (), ()),
        (SchedulePhase.DECODE, (), (3,)),
    ]

    # 2. 小 physical block pool 显存准入限流（capacity=3 但块池仅够 2 个请求并发）
    res_small = run_paged(
        model,
        make_requests(make_prompts([6, 6, 6]), [3, 3, 3]),
        3,
        block_size=4,
        num_blocks=5,
    )
    assert event_trace(res_small.events) == [
        (SchedulePhase.PREFILL, (0, 1), ()),
        (SchedulePhase.DECODE, (), ()),
        (SchedulePhase.DECODE, (), (0, 1)),
        (SchedulePhase.PREFILL, (2,), ()),
        (SchedulePhase.DECODE, (), ()),
        (SchedulePhase.DECODE, (), (2,)),
    ]

    # 3. EOS 提前退场归还物理块并立即补位
    prompts_eos = make_prompts([4, 6, 5])
    budgets_eos = [8, 8, 8]
    eos = serial_outputs(model, prompts_eos, budgets_eos)[0][2]
    res_eos = run_paged(
        model,
        make_requests(prompts_eos, budgets_eos),
        2,
        eos,
        stop_on_eos=True,
        block_size=4,
    )
    assert event_trace(res_eos.events) == [
        (SchedulePhase.PREFILL, (0, 1), ()),
        (SchedulePhase.DECODE, (), ()),
        (SchedulePhase.DECODE, (), (0,)),
        (SchedulePhase.PREFILL, (2,), ()),
        (SchedulePhase.DECODE, (), ()),
        (SchedulePhase.DECODE, (), ()),
        (SchedulePhase.DECODE, (), ()),
        (SchedulePhase.DECODE, (), ()),
        (SchedulePhase.DECODE, (), (1,)),
        (SchedulePhase.DECODE, (), ()),
        (SchedulePhase.DECODE, (), (2,)),
    ]


@pytest.mark.parametrize("block_size", [1, 4, 16])
@pytest.mark.parametrize("case", list(CASES))
def test_token_budget_outputs_match_serial(
    model, case, block_size, assert_token_budget_invariants
):
    lengths, budgets, arrivals, capacity = CASES[case]
    prompts = make_prompts(lengths)
    token_budget = max(
        capacity, 8
    )  # 8 小于 CASES 中最长 Prompt（12），覆盖 oversize prefill
    requests = make_requests(prompts, budgets, arrivals)

    result = run_paged(
        model,
        requests,
        capacity,
        block_size=block_size,
        token_budget=token_budget,
    )

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, budgets
    )
    assert_token_budget_invariants(result, token_budget)


def test_token_budget_with_small_pool_matches_serial_and_reuses_blocks(
    model, assert_token_budget_invariants
):
    """token budget 与 physical block pool 准入叠加：两者都是 FCFS 前缀截断，取交集后输出
    仍与串行一致。"""
    prompts = make_prompts([6, 6, 6, 6])
    budgets = [3, 3, 3, 3]
    # 块大小 4：每个请求峰值 8 Token = 2 块；池 = 1 个 null block + 4 块，只够 2 个请求并
    # 发（并发上限 3）
    result = run_paged(
        model,
        make_requests(prompts, budgets),
        3,
        block_size=4,
        num_blocks=5,
        token_budget=6,
    )

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, budgets
    )
    prefill_events = [e for e in result.events if e.phase is SchedulePhase.PREFILL]
    assert [e.admitted_request_ids for e in prefill_events] == [
        (0,),
        (1,),
        (2,),
        (3,),
    ]
    assert result.memory.kv_cache.paged_cache is not None
    assert result.memory.kv_cache.paged_cache.block_reuse_count > 0
    assert_token_budget_invariants(result, 6)


def test_pool_that_cannot_hold_one_request_is_rejected(model):
    requests = make_requests(make_prompts([10]), [5])  # 峰值 14 Token -> 4 块（块大小 4）
    with pytest.raises(ValueError, match="无法容纳单个请求"):
        run_paged(model, requests, 1, block_size=4, num_blocks=4)


def test_concurrent_growth_exhaustion_preempts_and_matches_serial(model):
    """Prompt 刚好能入场、但并发增长耗尽 physical block pool：触发 recompute 抢占并产出与
    串行一致的结果。"""
    prompts = make_prompts([4, 4])
    budgets = [6, 6]
    requests = make_requests(
        prompts, budgets
    )  # 块大小 4：Prompt 各 1 块，峰值各需 3 块；仅给 4 个可分配块（num_blocks=5）必触发抢占
    result = run_paged(model, requests, 2, block_size=4, num_blocks=5)
    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, budgets
    )


def test_paged_scheduling_rejects_none_batching(model):
    model_config, pool = model
    requests = make_requests(make_prompts([4]), [2])
    with pytest.raises(ValueError, match="仅支持"):
        run_scheduler(
            EngineConfig(
                PagedCacheConfig(),
                batching_method=BatchingMethod.NONE,
                scheduler_config=SchedulerConfig(max_running_requests=1),
            ),
            model_config,
            "cpu",
            requests,
            -1,
            resource_pool=pool,
        )


def test_paged_fixed_batching_enforces_wave_barrier_and_matches_serial(model):
    """Paged + FIXED 模式下：波次内短请求提前完成后不立即准入新请求，必须等整波排空才准入
    下一波。"""
    model_config, pool = model
    prompts = make_prompts([4, 6, 5])
    budgets = [2, 5, 3]
    requests = make_requests(prompts, budgets)

    fixed_res = run_scheduler(
        EngineConfig(
            PagedCacheConfig(block_size=4),
            batching_method=BatchingMethod.FIXED,
            scheduler_config=SchedulerConfig(max_running_requests=2),
        ),
        model_config,
        "cpu",
        requests,
        -1,
        stop_on_eos=False,
        resource_pool=pool,
    )
    cont_res = run_scheduler(
        EngineConfig(
            PagedCacheConfig(block_size=4),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(max_running_requests=2),
        ),
        model_config,
        "cpu",
        requests,
        -1,
        stop_on_eos=False,
        resource_pool=pool,
    )

    assert isinstance(fixed_res.kv_cache_config, PagedCacheConfig)
    assert fixed_res.batching_method is BatchingMethod.FIXED
    assert [s.token_ids for s in fixed_res.sequences] == serial_outputs(
        model, prompts, budgets
    )
    assert [s.token_ids for s in fixed_res.sequences] == [
        s.token_ids for s in cont_res.sequences
    ]
    # 请求 0 在第 2 步完成，但请求 1 要到第 5 步才完成；FIXED 波次屏障下，请求 2 必须等请
    # 求 1 完成后才准入。
    assert (
        fixed_res.request_metrics[2].admitted_ms
        >= fixed_res.request_metrics[1].completion_ms
    )
    assert (
        cont_res.request_metrics[2].admitted_ms
        == cont_res.request_metrics[0].completion_ms
    )


def test_generate_dispatches_paged_flag_and_result_mode_reports_it(model):
    model_config, pool = model
    prompts = make_prompts([4, 7, 5])
    opts = GenerationOptions(eos_token_id=-1, stop_on_eos=False)

    result = generate(
        PAGED_CONFIG,
        model_config,
        "cpu",
        prompts,
        [5, 3, 4],
        options=opts,
        resource_pool=pool,
    )
    fixed_paged_config = EngineConfig(
        PagedCacheConfig(block_size=4), batching_method=BatchingMethod.FIXED
    )
    fixed_result = generate(
        fixed_paged_config,
        model_config,
        "cpu",
        prompts,
        [5, 3, 4],
        options=opts,
        resource_pool=pool,
    )

    assert result.kv_cache_config == PagedCacheConfig(block_size=4)
    assert result.batching_method == BatchingMethod.CONTINUOUS
    assert result.schedule_metrics.max_running_requests == 3
    assert fixed_result.kv_cache_config == PagedCacheConfig(block_size=4)
    assert fixed_result.batching_method == BatchingMethod.FIXED
    assert fixed_result.schedule_metrics.max_running_requests == 3
    expected = serial_outputs(model, prompts, [5, 3, 4])
    assert [s.token_ids for s in result.sequences] == expected
    assert [s.token_ids for s in fixed_result.sequences] == expected


def test_generate_validates_paged_batching_method(model):
    model_config, _ = model
    opts = GenerationOptions(eos_token_id=-1)
    with pytest.raises(ValueError, match="continuous-batching"):
        generate(
            EngineConfig(PagedCacheConfig()),
            model_config,
            "cpu",
            [[1, 2, 3]],
            2,
            options=opts,
        )


def _assert_chunked_prefill_invariants(result, token_budget: int) -> None:
    prefill_events = [e for e in result.events if e.phase is SchedulePhase.PREFILL]
    for event in prefill_events:
        # ① padded chunk 成本恒不超硬预算，且不存在 oversize prefill
        assert event.num_scheduled_tokens <= token_budget
        assert not event.is_oversize_prefill
        assert event.physical_batch_size >= 1
    # ② 仍有 Decode 请求时不连续两步 PREFILL（decode protection）：前一步后 RunningQueue
    # 内有已进入 Decode 的请求
    for prev, curr in zip(result.events, result.events[1:]):
        if prev.phase is SchedulePhase.PREFILL and curr.phase is SchedulePhase.PREFILL:
            assert prev.num_generated_tokens == len(prev.finished_request_ids)
    # ③ 每个请求恰入场一次、恰完成一次；产出 Token 数等于各请求预算之和
    num_requests = len(result.sequences)
    assert sorted(i for e in result.events for i in e.admitted_request_ids) == list(
        range(num_requests)
    )
    assert sorted(i for e in result.events for i in e.finished_request_ids) == list(
        range(num_requests)
    )
    assert sum(e.num_generated_tokens for e in result.events) == sum(
        s.output_len for s in result.sequences
    )
    # ④ 指标与事件流一致
    sm = result.schedule_metrics
    assert sm.num_prefill_steps == len(prefill_events)
    assert sm.num_prefill_chunks == sum(e.physical_batch_size for e in prefill_events)
    assert sm.max_prefill_step_tokens == max(
        e.num_scheduled_tokens for e in prefill_events
    )
    assert sm.max_prefill_step_tokens <= token_budget
    assert sm.max_prefill_step_ms == max(e.step_ms for e in prefill_events)
    assert sm.num_oversize_prefill_steps == 0
    for request in result.request_metrics:
        assert (
            request.arrival_ms
            <= request.admitted_ms
            <= request.first_token_ms
            <= request.completion_ms
        )


@pytest.mark.parametrize("block_size", [1, 4, 16])
@pytest.mark.parametrize("case", list(CASES))
def test_chunked_prefill_outputs_match_serial(model, case, block_size):
    lengths, budgets, arrivals, capacity = CASES[case]
    prompts = make_prompts(lengths)
    token_budget = max(
        capacity, 8
    )  # 小于最长 Prompt（12）：长 Prompt 必然被切成多个 chunk
    requests = make_requests(prompts, budgets, arrivals)

    result = run_paged(
        model,
        requests,
        capacity,
        block_size=block_size,
        token_budget=token_budget,
        chunked=True,
    )

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, budgets
    )
    _assert_chunked_prefill_invariants(result, token_budget)


@pytest.mark.parametrize("token_budget", [2, 3, 5, 7, 64])
def test_chunked_prefill_matches_serial_across_budgets(model, token_budget):
    """预算从「每请求每步 1 个 Token」到「整段 Prompt 一步写满」：输出始终与串行逐
    位一致。"""
    prompts = make_prompts([13, 4, 9, 2, 16])
    budgets = [5, 7, 3, 6, 4]
    requests = make_requests(prompts, budgets, [0.0, 0.0, 0.0, 0.0001, 0.0002])

    result = run_paged(
        model,
        requests,
        2,
        block_size=4,
        token_budget=token_budget,
        chunked=True,
    )

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, budgets
    )
    _assert_chunked_prefill_invariants(result, token_budget)


def test_chunked_prefill_with_large_budget_degenerates_to_whole_prompt_prefill(
    model,
):
    prompts = make_prompts([6, 5, 7])
    requests = make_requests(prompts, [4, 4, 4])

    chunked = run_paged(model, requests, 3, block_size=4, token_budget=1000, chunked=True)
    baseline = run_paged(model, requests, 3, block_size=4)

    assert [s.token_ids for s in chunked.sequences] == [
        s.token_ids for s in baseline.sequences
    ]
    assert [e.phase for e in chunked.events] == [e.phase for e in baseline.events]
    assert chunked.schedule_metrics.num_prefill_chunks == len(prompts)


def test_chunked_prefill_long_prompt_does_not_block_in_flight_decode(model):
    """长 Prompt 到达时被切成多个 chunk，与在途请求的 Decode 交织；全局最长 Prefill 步
    token 数被硬预算约束。"""
    prompts = make_prompts([4, 40])
    requests = make_requests(prompts, [20, 3], [0.0, 0.0001])
    token_budget = 8

    chunked = run_paged(
        model,
        requests,
        2,
        block_size=4,
        token_budget=token_budget,
        chunked=True,
    )
    unchunked = run_paged(model, requests, 2, block_size=4, token_budget=token_budget)

    assert [s.token_ids for s in chunked.sequences] == [
        s.token_ids for s in unchunked.sequences
    ]
    assert chunked.schedule_metrics.max_prefill_step_tokens <= token_budget
    assert (
        unchunked.schedule_metrics.max_prefill_step_tokens == 40
    )  # 软预算下 oversize prefill 整段阻塞
    assert unchunked.schedule_metrics.num_oversize_prefill_steps == 1
    assert chunked.schedule_metrics.num_oversize_prefill_steps == 0
    # 请求 0 的 1 个 chunk + 请求 1（40 Token）独占预算时每步 8 Token 的 40 / 8 = 5 个
    # chunk
    assert chunked.schedule_metrics.num_prefill_chunks == 1 + 40 // token_budget
    # 在请求 1 的 Prefill 期间，请求 0 的 Decode 持续推进：存在夹在两个 PREFILL 之间的
    # DECODE
    phases = [e.phase for e in chunked.events]
    assert SchedulePhase.PREFILL in phases[phases.index(SchedulePhase.DECODE) :]


def test_chunked_prefill_with_small_pool_reserves_blocks_and_matches_serial(
    model,
):
    """块池只够 2 个请求并发：半截 Prefill 的块先行预留，不会因新请求抢块而卡死；释放后复
    用块，输出与串行一致。"""
    prompts = make_prompts([10, 10, 10, 10])
    budgets = [3, 3, 3, 3]
    requests = make_requests(prompts, budgets)
    # 块大小 4：每个请求峰值 12 Token = 3 块；池 = 1 个 null block + 6 块，并发上限 4 但只
    # 够 2 个请求
    result = run_paged(
        model,
        requests,
        4,
        block_size=4,
        num_blocks=7,
        token_budget=4,
        chunked=True,
    )

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, budgets
    )
    assert result.memory.kv_cache.paged_cache is not None
    assert result.memory.kv_cache.paged_cache.block_reuse_count > 0
    assert result.memory.kv_cache.paged_cache.peak_used_blocks <= 6
    _assert_chunked_prefill_invariants(result, 4)


def test_chunked_prefill_eos_stops_request_and_releases_its_blocks(model):
    prompts = make_prompts([9, 6, 11])
    budgets = [8, 8, 8]
    eos = serial_outputs(model, prompts, budgets)[0][2]
    requests = make_requests(prompts, budgets)

    result = run_paged(
        model,
        requests,
        2,
        eos,
        stop_on_eos=True,
        block_size=4,
        token_budget=4,
        chunked=True,
    )

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, budgets, eos, stop_on_eos=True
    )
    assert result.sequences[0].finish_reason == "stop"


def test_chunked_prefill_requires_paged_continuous_and_budget_not_below_capacity(
    model,
):
    model_config, pool = model
    requests = make_requests(make_prompts([4]), [2])
    policy = ChunkedPrefillConfig(4)
    with pytest.raises(ValueError, match="仅支持 paged-kv-cache"):
        run_scheduler(
            EngineConfig(
                DenseCacheConfig(),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(
                    max_running_requests=2, batching_policy=policy
                ),
            ),
            model_config,
            "cpu",
            requests,
            -1,
            resource_pool=pool,
        )
    with pytest.raises(ValueError, match="仅支持 continuous-batching"):
        run_scheduler(
            EngineConfig(
                PagedCacheConfig(block_size=4),
                batching_method=BatchingMethod.FIXED,
                scheduler_config=SchedulerConfig(
                    max_running_requests=2, batching_policy=policy
                ),
            ),
            model_config,
            "cpu",
            requests,
            -1,
            resource_pool=pool,
        )
    with pytest.raises(ValueError, match="不能小于 max_running_requests"):
        run_paged(model, requests, 8, block_size=4, token_budget=4, chunked=True)


def test_run_scheduler_captures_first_token_logits_across_backends(model):
    import torch

    from mini_infra.verification.smoke import dense_eager_forward

    model_config, pool = model
    raw_model = pool.acquire_model(model_config, "cpu")
    shared = [3, 5, 7, 9, 11, 13]
    prompts = [shared + [17, 19], shared + [23], [29, 31, 37, 41, 43]]
    requests = make_requests(prompts, [3, 2, 4], [0.0, 0.1, 0.1])
    with torch.inference_mode():
        expected = [
            dense_eager_forward(raw_model, torch.tensor([p]))[0][0, -1, :].float()
            for p in prompts
        ]

    default_run = run_scheduler(
        EngineConfig(
            DenseCacheConfig(),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(max_running_requests=2),
        ),
        model_config,
        "cpu",
        requests,
        -1,
        stop_on_eos=False,
        resource_pool=pool,
    )
    assert default_run.first_token_logits is None

    configs = [
        EngineConfig(
            DenseCacheConfig(),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(max_running_requests=2),
        ),
        EngineConfig(
            PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=2,
                batching_policy=ChunkedPrefillConfig(4),
            ),
        ),
        EngineConfig(
            PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=2,
                batching_policy=RaggedBatchConfig(4),
            ),
        ),
    ]
    for cfg in configs:
        res = run_scheduler(
            cfg,
            model_config,
            "cpu",
            requests,
            -1,
            stop_on_eos=False,
            should_capture_first_token_logits=True,
            resource_pool=pool,
        )
        assert res.first_token_logits is not None
        assert len(res.first_token_logits) == len(prompts)
        for captured, ref in zip(res.first_token_logits, expected):
            assert captured.device.type == "cpu" and captured.dtype is torch.float32
            assert torch.allclose(captured, ref, atol=1e-5)


# ---------------------------------------------------------------------------
# ragged-batch 端到端测试（统一 Token-Budget P+D 混批）
# ---------------------------------------------------------------------------


def _assert_ragged_batch_invariants(result, token_budget: int) -> None:
    """ragged-batch 核心不变量：硬预算、零 Padding 计费、零 oversize、首尾完备与指
    标自洽。"""
    prefill_bearing = [
        e
        for e in result.events
        if e.phase in (SchedulePhase.PREFILL, SchedulePhase.MIXED)
    ]
    assert prefill_bearing
    for event in result.events:
        assert event.num_scheduled_tokens <= token_budget
        assert not event.is_oversize_prefill
        assert event.physical_batch_size >= 1
    num_requests = len(result.sequences)
    assert sorted(i for e in result.events for i in e.admitted_request_ids) == list(
        range(num_requests)
    )
    assert sorted(i for e in result.events for i in e.finished_request_ids) == list(
        range(num_requests)
    )
    assert sum(e.num_generated_tokens for e in result.events) == sum(
        s.output_len for s in result.sequences
    )
    sm = result.schedule_metrics
    assert sm.num_prefill_steps == sum(
        1 for e in result.events if e.phase is SchedulePhase.PREFILL
    )
    assert sm.num_decode_steps == sum(
        1 for e in result.events if e.phase is SchedulePhase.DECODE
    )
    assert sm.num_mixed_steps == sum(
        1 for e in result.events if e.phase is SchedulePhase.MIXED
    )
    assert sm.num_prefill_chunks == sum(e.num_prefill_chunks for e in prefill_bearing)
    assert sm.max_prefill_step_tokens == max(
        e.num_scheduled_tokens for e in prefill_bearing
    )
    assert sm.max_prefill_step_tokens <= token_budget
    assert sm.max_prefill_step_ms == max(e.step_ms for e in prefill_bearing)
    assert sm.num_oversize_prefill_steps == 0
    assert result.batch_info.padding_efficiency == pytest.approx(1.0)


@pytest.mark.parametrize("block_size", [1, 4, 16])
@pytest.mark.parametrize("case", list(CASES))
def test_ragged_batch_outputs_match_serial(model, case, block_size):
    lengths, budgets, arrivals, capacity = CASES[case]
    prompts = make_prompts(lengths)
    token_budget = max(capacity, 8)
    requests = make_requests(prompts, budgets, arrivals)

    result = run_paged(
        model,
        requests,
        capacity,
        block_size=block_size,
        token_budget=token_budget,
        ragged=True,
    )

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, budgets
    )
    _assert_ragged_batch_invariants(result, token_budget)


@pytest.mark.parametrize("token_budget", [2, 3, 5, 7, 64])
def test_ragged_batch_matches_serial_across_budgets(model, token_budget):
    """预算从最小极限（== max_running_requests）到整批一步写满：输出与串行逐位一致。"""
    prompts = make_prompts([13, 4, 9, 2, 16])
    budgets = [5, 7, 3, 6, 4]
    requests = make_requests(prompts, budgets, [0.0, 0.0, 0.0, 0.0001, 0.0002])

    result = run_paged(
        model,
        requests,
        2,
        block_size=4,
        token_budget=token_budget,
        ragged=True,
    )

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, budgets
    )
    _assert_ragged_batch_invariants(result, token_budget)


def test_ragged_batch_co_schedules_long_prefill_with_decode_in_fewer_steps(model):
    """长 Prompt 到达时直接与在途 Decode 在同一步 MIXED 混批执行，步数显著少于 P/D 相位交
    替的 chunked-prefill。"""
    prompts = make_prompts([4, 40])
    requests = make_requests(prompts, [20, 3], [0.0, 0.0001])
    token_budget = 8

    ragged = run_paged(
        model,
        requests,
        2,
        block_size=4,
        token_budget=token_budget,
        ragged=True,
    )
    chunked = run_paged(
        model,
        requests,
        2,
        block_size=4,
        token_budget=token_budget,
        chunked=True,
    )

    assert [s.token_ids for s in ragged.sequences] == [
        s.token_ids for s in chunked.sequences
    ]
    assert ragged.schedule_metrics.num_mixed_steps > 0
    assert chunked.schedule_metrics.num_mixed_steps == 0
    assert len(ragged.events) < len(chunked.events)
    _assert_ragged_batch_invariants(ragged, token_budget)


def test_ragged_batch_eos_stops_request_and_releases_its_blocks(model):
    prompts = make_prompts([9, 6, 11])
    budgets = [8, 8, 8]
    eos = serial_outputs(model, prompts, budgets)[0][2]
    requests = make_requests(prompts, budgets)

    result = run_paged(
        model,
        requests,
        2,
        eos,
        stop_on_eos=True,
        block_size=4,
        token_budget=4,
        ragged=True,
    )

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, budgets, eos, stop_on_eos=True
    )
    assert result.sequences[0].finish_reason == "stop"
    _assert_ragged_batch_invariants(result, 4)


def test_ragged_batch_requires_paged_continuous_and_budget_not_below_capacity(model):
    model_config, pool = model
    requests = make_requests(make_prompts([4]), [2])
    policy = RaggedBatchConfig(4)
    with pytest.raises(ValueError, match="仅支持 paged-kv-cache"):
        run_scheduler(
            EngineConfig(
                DenseCacheConfig(),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(
                    max_running_requests=2, batching_policy=policy
                ),
            ),
            model_config,
            "cpu",
            requests,
            -1,
            resource_pool=pool,
        )
    with pytest.raises(ValueError, match="仅支持 continuous-batching"):
        run_scheduler(
            EngineConfig(
                PagedCacheConfig(block_size=4),
                batching_method=BatchingMethod.FIXED,
                scheduler_config=SchedulerConfig(
                    max_running_requests=2, batching_policy=policy
                ),
            ),
            model_config,
            "cpu",
            requests,
            -1,
            resource_pool=pool,
        )
    with pytest.raises(ValueError, match="不能小于 max_running_requests"):
        run_paged(model, requests, 8, block_size=4, token_budget=4, ragged=True)


# ---------------------------------------------------------------------------
# recompute Preemption 端到端测试（受限 num_blocks 下与串行输出及首 Token Logits 严格对
# 齐）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "policy",
    [
        PrefillFirstConfig(),
        TokenBudgetConfig(16),
        ChunkedPrefillConfig(8),
        RaggedBatchConfig(8),
    ],
)
@pytest.mark.parametrize("is_prefix_caching_enabled", [False, True])
def test_recompute_preemption_end_to_end_matches_serial_and_first_token_logits(
    model, policy, is_prefix_caching_enabled
):
    """紧缺 physical block 池强迫触发多次 recompute：各策略与 prefix caching 组合下输出与
    首字 Logits 逐位一致。"""
    import torch

    model_config, pool = model
    prompts = make_prompts([8, 8, 8, 8])
    budgets = [
        8,
        8,
        8,
        8,
    ]  # 单请求峰值 15 Token = 4 块；3 并发需 12 块，仅给 7 个可分配块（num_blocks=8）必触发抢占
    requests = make_requests(prompts, budgets, [0.0, 0.0, 0.0, 0.0001])

    tight = run_scheduler(
        EngineConfig(
            PagedCacheConfig(
                block_size=4,
                num_blocks=8,
                is_prefix_caching_enabled=is_prefix_caching_enabled,
            ),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=3, batching_policy=policy
            ),
        ),
        model_config,
        "cpu",
        requests,
        -1,
        stop_on_eos=False,
        should_capture_first_token_logits=True,
        resource_pool=pool,
    )
    roomy = run_scheduler(
        EngineConfig(
            PagedCacheConfig(
                block_size=4,
                is_prefix_caching_enabled=is_prefix_caching_enabled,
            ),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=3, batching_policy=policy
            ),
        ),
        model_config,
        "cpu",
        requests,
        -1,
        stop_on_eos=False,
        should_capture_first_token_logits=True,
        resource_pool=pool,
    )

    assert [s.token_ids for s in tight.sequences] == serial_outputs(
        model, prompts, budgets
    )
    assert [s.token_ids for s in tight.sequences] == [
        s.token_ids for s in roomy.sequences
    ]
    # 每条请求仅首次入场记入 admitted_request_ids，重算不重复计数
    assert sorted(i for e in tight.events for i in e.admitted_request_ids) == list(
        range(len(requests))
    )
    assert sorted(i for e in tight.events for i in e.finished_request_ids) == list(
        range(len(requests))
    )
    # 抢占重算完成时不得覆写首 Token Logits
    assert tight.first_token_logits is not None and roomy.first_token_logits is not None
    for got, ref in zip(tight.first_token_logits, roomy.first_token_logits):
        assert torch.allclose(got, ref, atol=1e-5)
    # ScheduleEvent / ScheduleMetrics 抢占与重算统计自洽
    assert tight.schedule_metrics.num_preemptions > 0
    assert tight.schedule_metrics.num_preemptions == sum(
        len(e.preempted_request_ids) for e in tight.events
    )
    assert tight.schedule_metrics.num_recomputed_tokens == sum(
        e.num_recomputed_tokens for e in tight.events
    )
    if not is_prefix_caching_enabled:
        assert tight.schedule_metrics.num_recomputed_tokens > 0
    assert roomy.schedule_metrics.num_preemptions == 0
    assert roomy.schedule_metrics.num_recomputed_tokens == 0
