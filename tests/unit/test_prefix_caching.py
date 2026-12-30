"""prefix caching 的单元与端到端测试。

1. control plane（纯 CPU，无 torch）：block hash 链、computed blocks 查找与 prompt_len - 1
   上限、引用计数共享、
   惰性 LRU 淘汰（尾块先淘汰）、入场准入对空闲 cached block 的计费；
2. 端到端（CPU tiny 模型，float32，贪心解码）：启用 prefix caching 后各 batching policy /
   block size / 并发度下
   逐请求输出与串行 generate、未启用 prefix caching 逐位一致，且命中部分确实跳过 Prefill
   计算。
"""

import pytest

from mini_infra.config import (
    BatchingMethod,
    ChunkedPrefillConfig,
    DenseCacheConfig,
    EngineConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    TokenBudgetConfig,
    kv_cache_config_from_str,
)
from mini_infra.core import (
    BlockHash,
    ComputedBlocks,
    KVCacheManager,
    Request,
    RequestState,
    RequestStatus,
    SchedulePhase,
    hash_block_tokens,
    make_requests,
)
from mini_infra.engine import run_scheduler
from mini_infra.entrypoints import GenerationOptions, generate
from mini_infra.worker import open_resource_pool

# ---------------------------------------------------------------------------
# control plane：KVCacheManager / BlockPool
# ---------------------------------------------------------------------------


def _prefill(manager: KVCacheManager, request: Request) -> list[int]:
    """模拟一次入场 + 整段 Prompt Prefill + K/V 落盘后登记 cached block，返回 block
    table。"""
    state = RequestState(request)
    computed = manager.get_computed_blocks(state)
    assert (
        manager.allocate_slots(
            request.request_idx,
            request.prompt_len - computed.num_tokens,
            local_computed_blocks=computed,
        )
        is not None
    )
    manager.record_prefix_cache_lookup(
        request.request_idx, request.prompt_len, computed.num_tokens
    )
    state.cache_length = request.prompt_len
    manager.cache_blocks(state)
    return manager.block_table(request.request_idx)


def test_hash_block_tokens_chains_parent_and_compares_token_ids():
    root = hash_block_tokens(None, [1, 2])
    assert root == hash_block_tokens(None, (1, 2))
    assert isinstance(root, BlockHash) and root.token_ids == (1, 2)
    # 同一块 Token、不同父块：hash 不同（block hash 覆盖整段前缀）
    assert hash_block_tokens(root, [3, 4]) != hash_block_tokens(
        hash_block_tokens(None, [9, 9]), [3, 4]
    )
    assert hash_block_tokens(root, [3, 4]) == hash_block_tokens(
        hash_block_tokens(None, [1, 2]), [3, 4]
    )
    # hash_value 碰撞但 Token 不同也不会被视作同一 block hash
    assert BlockHash(7, (1,)) != BlockHash(7, (2,))


def test_get_computed_blocks_matches_longest_full_block_prefix_and_keeps_last_token():
    manager = KVCacheManager(block_size=4, num_blocks=8, is_prefix_caching_enabled=True)
    owner = Request(0, tuple(range(1, 11)), 4)  # 10 Token：2 个满块 + 1 个半块
    assert manager._get_computed_blocks(RequestState(owner)) == []
    assert _prefill(manager, owner) == [1, 2, 3]
    assert manager.block_pool.num_cached_blocks == 2  # 半块不登记

    shares_two_blocks = RequestState(Request(1, (*range(1, 9), 50, 51, 52), 4))
    assert manager.get_computed_blocks(shares_two_blocks) == ComputedBlocks((1, 2), 8)
    # Prompt 恰为 2 个满块：最多命中 (8 - 1) // 4 = 1 块，保留最后一个 Token 前向计算首
    # Token logits
    assert manager._get_computed_blocks(
        RequestState(Request(2, tuple(range(1, 9)), 4))
    ) == [1]
    # 首块不同则整条链断开；第二块不同只命中首块
    assert (
        manager._get_computed_blocks(RequestState(Request(3, (99, *range(2, 11)), 4)))
        == []
    )
    assert manager._get_computed_blocks(
        RequestState(Request(4, (1, 2, 3, 4, 9, 9, 9, 9, 1), 4))
    ) == [1]


def test_computed_blocks_are_shared_by_reference_count_and_survive_owner_release():
    manager = KVCacheManager(block_size=4, num_blocks=8, is_prefix_caching_enabled=True)
    _prefill(manager, Request(0, tuple(range(1, 11)), 4))
    sharer = RequestState(Request(1, (*range(1, 9), 50, 51, 52), 4))

    computed = manager.get_computed_blocks(sharer)
    assert computed == ComputedBlocks((1, 2), 8)
    # 只读查询不改引用计数
    assert [manager.block_pool.blocks[b].ref_cnt for b in (1, 2, 3)] == [1, 1, 1]
    assert manager.allocate_slots(1, 3, local_computed_blocks=computed) == (4,)
    with pytest.raises(AssertionError, match="local_computed_blocks 仅允许用于"):
        manager.allocate_slots(1, 1, local_computed_blocks=ComputedBlocks((), 0))
    manager.record_prefix_cache_lookup(1, sharer.request.prompt_len, computed.num_tokens)
    assert [manager.block_pool.blocks[b].ref_cnt for b in (1, 2, 3)] == [
        2,
        2,
        1,
    ]
    assert manager.block_table(1) == [1, 2, 4]
    assert manager.num_used_blocks == 4
    assert (
        manager.stats.prefix_cache_queried_tokens,
        manager.stats.initial_prefix_cache_hit_tokens,
    ) == (10 + 11, 8)

    manager.free(0)  # 共享块仍被请求 1 引用：只有私有块 3 回到 free block queue
    assert manager.num_used_blocks == 3
    manager.free(1)
    assert manager.num_used_blocks == 0
    # 引用计数归零后 cached block 保留 block hash（惰性淘汰），仍可被后续请求命中
    assert manager.block_pool.num_cached_blocks == 2
    assert manager._get_computed_blocks(
        RequestState(Request(2, (*range(1, 9), 7), 1))
    ) == [
        1,
        2,
    ]


def test_lazy_eviction_reuses_lru_free_blocks_and_evicts_tail_blocks_first():
    manager = KVCacheManager(
        block_size=2, num_blocks=4, is_prefix_caching_enabled=True
    )  # 3 个可分配块
    assert _prefill(manager, Request(0, (1, 2, 3, 4, 5), 1)) == [1, 2, 3]
    manager.free(0)  # 逆序释放：free block queue 次序为 3, 2, 1

    assert manager.get_computed_blocks(
        RequestState(Request(1, (7, 8, 9), 1))
    ) == ComputedBlocks((), 0)
    assert manager.allocate_slots(1, 3) == (
        3,
        2,
    )  # 取队首 3（无 block hash）与 2（淘汰其 block hash）
    assert manager.block_table(1) == [3, 2]
    assert manager.stats.prefix_cache_block_eviction_count == 1
    assert manager.block_pool.num_cached_blocks == 1
    # 根块 1 仍保留：前缀 (1, 2) 命中，第二块已被淘汰；容量不足时原子返回 None（零副作用）
    hit_one = manager.get_computed_blocks(RequestState(Request(2, (1, 2, 3, 4, 6), 1)))
    assert hit_one == ComputedBlocks((1,), 2)
    assert manager.allocate_slots(2, 3, local_computed_blocks=hit_one) is None
    assert manager.block_pool.blocks[1].ref_cnt == 0
    assert manager.num_free_blocks == 1


def test_num_admissible_charges_free_cached_hits_once():
    manager = KVCacheManager(
        block_size=2, num_blocks=6, is_prefix_caching_enabled=True
    )  # 5 个可分配块
    _prefill(manager, Request(0, (1, 2, 3, 4, 5), 1))
    manager.free(0)  # 5 块全空闲，其中块 1、2 为 cached block（位于队尾）
    first = RequestState(
        Request(1, (1, 2, 3, 4, 9), 1)
    )  # 命中 [1, 2]：新块 1 + 引用 2 个空闲 cached block = 3
    second = RequestState(
        Request(2, (1, 2, 3, 4, 8), 1)
    )  # 同样命中 [1, 2]，但已被 first 计费：只需新块 1（若重复计费则 3 + 3 > 5 会失败）
    third = RequestState(Request(3, (7, 7, 7), 1))  # 需 2 块（剩余 1 块放不下）

    assert manager.num_admissible([first, second, third], ()) == 2
    # 在途请求（Prompt 3 Token = 2 块，已分配 2 Token = 1 个冷块，剩余 4 空闲块）预留 1
    # 块，剩余预算 4 - 1 = 3 块只够 first
    in_flight = RequestState(
        Request(99, (7, 7, 7), 1), status=RequestStatus.RUNNING, cache_length=2
    )
    assert manager.allocate_slots(99, 2) is not None
    assert manager.num_admissible([first, second], [in_flight]) == 1


def test_disabled_manager_never_hits_or_caches():
    manager = KVCacheManager(block_size=2, num_blocks=5)
    request = Request(0, (1, 2, 3, 4, 5), 1)
    _prefill(manager, request)
    manager.free(0)
    assert manager.block_pool.num_cached_blocks == 0
    assert (
        manager._get_computed_blocks(RequestState(Request(1, (1, 2, 3, 4, 5), 1))) == []
    )
    assert (
        manager.stats.prefix_cache_queried_tokens,
        manager.stats.initial_prefix_cache_hit_tokens,
    ) == (0, 0)


def test_cache_blocks_handles_multi_token_jump_and_recompute_prefix_hits():
    manager = KVCacheManager(block_size=4, num_blocks=8, is_prefix_caching_enabled=True)
    state = RequestState(
        Request(0, (1, 2, 3), 8),
        status=RequestStatus.RUNNING,
        batch_slot_idx=0,
        admitted_ms=1.0,
    )
    assert manager.get_computed_blocks(state) == ComputedBlocks((), 0)
    assert manager.allocate_slots(0, 9) == (1, 2, 3)
    manager.record_prefix_cache_lookup(0, state.request.prompt_len, 0)
    for tok in (4, 5, 6, 7, 8, 9, 10):
        state.append_token(tok, float(tok))
    # 模拟重算推进跳过块边界（cache_length 从 0 跳至 9，非 block_size 整数倍）：前 2 个满
    # 块仍须全部登记
    state.cache_length = 9
    manager.cache_blocks(state)
    assert manager.block_pool.num_cached_blocks == 2
    assert (
        manager.stats.prefix_cache_queried_tokens,
        manager.stats.initial_prefix_cache_hit_tokens,
    ) == (3, 0)

    # 抢占释放后重新入场：all_token_ids 长度为 10，可命中包含已生成 Token 在内的前 2 块（8
    # Token），
    # 且重算入场不重复累加初始 Prompt 命中统计
    manager.free(0)
    state.mark_preempted()
    assert state.num_preemptions == 1 and state.cache_length == 0
    assert state.admitted_ms == 1.0 and state.first_token_ms == 4.0
    computed_after = manager.get_computed_blocks(state)
    assert computed_after == ComputedBlocks((1, 2), 8)
    assert manager.allocate_slots(0, 0, local_computed_blocks=computed_after) == ()
    assert (
        manager.stats.prefix_cache_queried_tokens,
        manager.stats.initial_prefix_cache_hit_tokens,
    ) == (3, 0)


def test_prefix_caching_config_requires_paged_kv_cache():
    assert kv_cache_config_from_str(
        "paged-kv-cache", is_prefix_caching_enabled=True
    ) == PagedCacheConfig(is_prefix_caching_enabled=True)
    assert str(PagedCacheConfig(block_size=8, is_prefix_caching_enabled=True)) == (
        "paged-kv-cache(block_size=8,prefix_caching)"
    )
    assert str(PagedCacheConfig(block_size=8)) == "paged-kv-cache(block_size=8)"
    with pytest.raises(ValueError, match="prefix caching 仅支持 paged-kv-cache"):
        kv_cache_config_from_str("dense-kv-cache", is_prefix_caching_enabled=True)


# ---------------------------------------------------------------------------
# 端到端：run_scheduler
# ---------------------------------------------------------------------------

SHARED_PREFIX = [(j * 5) % 90 + 1 for j in range(10)]


@pytest.fixture(scope="module")
def resource_pool():
    with open_resource_pool() as pool:
        yield pool


@pytest.fixture
def model(diverse_model_config, resource_pool):
    return diverse_model_config


def shared_prefix_prompts(suffix_lens: list[int]) -> list[list[int]]:
    return [
        SHARED_PREFIX + [(i * 11 + j * 7) % 90 + 1 for j in range(n)]
        for i, n in enumerate(suffix_lens)
    ]


def serial_outputs(model, prompts, budgets) -> list[list[int]]:
    opts = GenerationOptions(eos_token_id=-1, stop_on_eos=False)
    return [
        generate(
            EngineConfig(DenseCacheConfig()),
            model,
            "cpu",
            [prompt],
            budget,
            options=opts,
        )
        .sequences[0]
        .token_ids
        for prompt, budget in zip(prompts, budgets)
    ]


PREFILL_FIRST = PrefillFirstConfig()


def run_paged(
    model,
    requests,
    capacity,
    policy=PREFILL_FIRST,
    method=BatchingMethod.CONTINUOUS,
    **config,
):
    return run_scheduler(
        EngineConfig(
            PagedCacheConfig(**config),
            batching_method=method,
            scheduler_config=SchedulerConfig(
                max_running_requests=capacity, batching_policy=policy
            ),
        ),
        model,
        "cpu",
        requests,
        -1,
        stop_on_eos=False,
    )


def _num_padded_prefill_tokens(result) -> int:
    return sum(
        e.num_scheduled_tokens for e in result.events if e.phase is SchedulePhase.PREFILL
    )


POLICIES = {
    "prefill-first": PrefillFirstConfig(),
    "token-budget": TokenBudgetConfig(16),
    "chunked-prefill": ChunkedPrefillConfig(8),
}


@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("block_size", [1, 3, 4])
@pytest.mark.parametrize("policy", list(POLICIES))
def test_prefix_caching_outputs_match_serial_and_skip_cached_prefill(
    model, policy, block_size, capacity
):
    prompts = shared_prefix_prompts([3, 5, 2, 6])
    budgets = [4, 3, 5, 2]
    requests = make_requests(prompts, budgets, [0.0, 0.0, 0.0001, 0.0002])

    enabled = run_paged(
        model,
        requests,
        capacity,
        POLICIES[policy],
        block_size=block_size,
        is_prefix_caching_enabled=True,
    )
    disabled = run_paged(
        model, requests, capacity, POLICIES[policy], block_size=block_size
    )

    expected = serial_outputs(model, prompts, budgets)
    assert [s.token_ids for s in enabled.sequences] == expected
    assert [s.token_ids for s in disabled.sequences] == expected
    # 首个请求冷启动无命中；后续请求命中公共前缀的整块（命中长度恒为 block_size 的整数倍）
    cached = [s.initial_prefix_cache_hit_tokens for s in enabled.sequences]
    assert cached[0] == 0 and sum(cached) > 0
    assert all(n % block_size == 0 and n <= len(SHARED_PREFIX) for n in cached)
    assert all(s.initial_prefix_cache_hit_tokens == 0 for s in disabled.sequences)
    # 命中部分不再计入 Prefill 计费 Token；画像统计与逐请求命中一致
    assert _num_padded_prefill_tokens(enabled) < _num_padded_prefill_tokens(disabled)
    profile = enabled.memory.kv_cache.paged_cache
    assert profile is not None
    assert profile.initial_prefix_cache_hit_tokens == sum(cached)
    assert profile.prefix_cache_queried_tokens == sum(len(p) for p in prompts)
    # 每个请求恰入场一次（入场首 chunk 起点为命中长度而非 0）
    assert sorted(i for e in enabled.events for i in e.admitted_request_ids) == list(
        range(len(requests))
    )


def test_identical_prompt_hits_all_but_the_last_token_block(model):
    prompt = shared_prefix_prompts([2])[0]  # 12 Token
    requests = make_requests([prompt, prompt], [3, 3])

    result = run_paged(model, requests, 1, block_size=4, is_prefix_caching_enabled=True)

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, [prompt, prompt], [3, 3]
    )
    # 最多命中 (12 - 1) // 4 = 2 块：最后一个满块须重算以产出首 Token logits
    assert [s.initial_prefix_cache_hit_tokens for s in result.sequences] == [0, 8]


def test_running_request_blocks_are_shared_while_it_decodes(model):
    """后到请求命中仍在 Decode 的请求已写满的 Prompt 块：共享 physical block，峰值占用低于
    未启用时。"""
    prompts = shared_prefix_prompts([2, 3])
    budgets = [12, 4]
    requests = make_requests(prompts, budgets, [0.0, 0.0001])

    enabled = run_paged(model, requests, 2, block_size=2, is_prefix_caching_enabled=True)
    disabled = run_paged(model, requests, 2, block_size=2)

    assert [s.token_ids for s in enabled.sequences] == serial_outputs(
        model, prompts, budgets
    )
    assert enabled.sequences[1].initial_prefix_cache_hit_tokens == len(SHARED_PREFIX)
    assert (
        enabled.memory.kv_cache.paged_cache.peak_used_blocks
        < disabled.memory.kv_cache.paged_cache.peak_used_blocks
    )


def test_generated_token_blocks_are_cached_for_multi_turn_prompts(model):
    """多轮对话：下一轮 Prompt = 上一轮 Prompt + 输出 + 新问题，命中范围覆盖上一轮 Decode
    写满的块。"""
    first_prompt = shared_prefix_prompts([0])[0][:6]
    first_output = serial_outputs(model, [first_prompt], [10])[0]
    second_prompt = first_prompt + first_output + [7, 8, 9]  # 19 Token
    prompts = [first_prompt, second_prompt]
    requests = make_requests(prompts, [10, 3])

    result = run_paged(model, requests, 1, block_size=4, is_prefix_caching_enabled=True)

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, [10, 3]
    )
    # 首轮写入 K/V 的 Token 为 6 + 9 = 15 个（最后一个生成 Token 不前向）：3 个满块 = 12
    # Token，超出首轮 Prompt
    assert result.sequences[1].initial_prefix_cache_hit_tokens == 12


def test_tight_pool_evicts_cached_blocks_and_stays_correct(model):
    groups = [[(g * 13 + j * 3) % 90 + 1 for j in range(8)] for g in range(3)]
    prompts = [groups[g] + [g + 1, g + 2] for g in (0, 1, 2, 0)]  # A, B, C, A
    budgets = [3, 3, 3, 3]
    requests = make_requests(prompts, budgets)
    expected = serial_outputs(model, prompts, budgets)

    # 自动推导的最小 pool（并发 1：仅 3 个可分配块）：B、C 入场即淘汰 A 的 cached block，A
    # 再次到来未命中
    tight = run_paged(model, requests, 1, block_size=4, is_prefix_caching_enabled=True)
    assert [s.token_ids for s in tight.sequences] == expected
    assert tight.memory.kv_cache.paged_cache.prefix_cache_block_eviction_count > 0
    assert tight.sequences[3].initial_prefix_cache_hit_tokens == 0

    # 更大的 pool 可同时保留三组前缀：A 再次到来命中其 8 Token 前缀
    roomy = run_paged(
        model,
        requests,
        1,
        block_size=4,
        num_blocks=16,
        is_prefix_caching_enabled=True,
    )
    assert [s.token_ids for s in roomy.sequences] == expected
    assert roomy.sequences[3].initial_prefix_cache_hit_tokens == 8


def test_prefix_caching_with_fixed_batching_matches_serial(model):
    prompts = shared_prefix_prompts([3, 4, 2, 5])
    budgets = [3, 2, 4, 3]
    requests = make_requests(prompts, budgets)

    result = run_paged(
        model,
        requests,
        2,
        method=BatchingMethod.FIXED,
        block_size=4,
        is_prefix_caching_enabled=True,
    )

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, budgets
    )
    # 第二波请求命中第一波写入的公共前缀块
    assert [s.initial_prefix_cache_hit_tokens for s in result.sequences] == [0, 0, 8, 8]


def test_same_middle_block_under_different_prefix_never_hits(model):
    """不同历史上下文下的相同中间块：链式 block hash 不同，端到端调度绝不误命中。"""
    same_second_block = [53, 59, 61, 67]
    prompts = [
        [2, 3, 5, 7, *same_second_block, 71],
        [11, 13, 17, 19, *same_second_block, 73],
    ]
    budgets = [3, 3]
    requests = make_requests(prompts, budgets)

    result = run_paged(
        model,
        requests,
        1,
        policy=ChunkedPrefillConfig(4),
        block_size=4,
        is_prefix_caching_enabled=True,
    )

    assert [s.token_ids for s in result.sequences] == serial_outputs(
        model, prompts, budgets
    )
    assert [s.initial_prefix_cache_hit_tokens for s in result.sequences] == [0, 0]


def test_engine_core_rejects_unreleased_blocks_when_idle(model):
    from mini_infra.engine import EngineCore, EngineLayout

    engine = EngineCore(
        engine_config=EngineConfig(
            kv_cache_config=PagedCacheConfig(
                block_size=4, is_prefix_caching_enabled=True
            ),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=1, batching_policy=RaggedBatchConfig(token_budget=4)
            ),
        ),
        model_config=model,
        device="cpu",
        layout=EngineLayout(
            num_blocks=4,
            max_blocks_per_req=3,
            max_running_requests=1,
        ),
    )
    assert not hasattr(engine, "kv_cache_manager")
    assert engine.scheduler.kv_cache_manager.allocate_slots(0, 5) == (1, 2)
    # RunningQueue 排空时若仍有未释放块则触发守恒断言
    with pytest.raises(AssertionError, match="num_used_blocks="):
        engine._assert_idle_blocks_released()
    engine.scheduler.kv_cache_manager.free(0)
    engine._assert_idle_blocks_released()
