"""Paged KV Cache 逻辑块管理（FreeKVCacheBlockQueue / KVCacheManager）的单元测试（纯 CPU
control plane，无 torch）。"""

from collections.abc import Sequence

import pytest

from mini_infra.config import (
    BatchingMethod,
    DenseCacheConfig,
    EngineConfig,
    PagedCacheConfig,
    SchedulerConfig,
)
from mini_infra.core import (
    EMPTY_COMPUTED_BLOCKS,
    NULL_BLOCK_ID,
    BaseKVCacheManager,
    ComputedBlocks,
    FreeKVCacheBlockQueue,
    KVCacheManager,
    KVCacheStats,
    Request,
    RequestState,
    RequestStatus,
    infer_num_blocks_in_pool,
    num_blocks_for_tokens,
)
from mini_infra.core.legacy import (
    NULL_KV_CACHE_MANAGER,
    NullKVCacheManager,
    PhaseExclusiveIterationScheduler,
)


def test_num_blocks_for_tokens_rounds_up():
    assert [num_blocks_for_tokens(n, 4) for n in (1, 4, 5, 8, 9)] == [
        1,
        1,
        2,
        2,
        3,
    ]


def test_free_kv_cache_block_queue_never_hands_out_null_block_and_reuses_fifo():
    queue = FreeKVCacheBlockQueue(num_blocks=5, stats=KVCacheStats())
    assert queue.num_free_blocks == 4 and queue.num_used_blocks == 0

    first = queue.allocate(3)
    assert first == [1, 2, 3] and NULL_BLOCK_ID not in first
    assert queue.num_free_blocks == 1 and queue.num_used_blocks == 3

    queue.free([2, 1])
    # FIFO：未分配的 4 先出，其后是先释放的 2、再释放的 1
    assert queue.allocate(3) == [4, 2, 1]
    with pytest.raises(RuntimeError, match="空闲块不足"):
        queue.allocate(1)


def test_free_kv_cache_block_queue_requires_at_least_one_allocatable_block():
    with pytest.raises(ValueError, match="num_blocks"):
        FreeKVCacheBlockQueue(num_blocks=1, stats=KVCacheStats())


def test_allocate_slots_appends_blocks_only_when_crossing_a_block_boundary():
    manager = KVCacheManager(block_size=4, num_blocks=8)

    assert manager.allocate_slots(7, 5) == (1, 2)  # prompt 5 -> 2 块
    assert manager.block_table(7) == [1, 2]
    for _ in range(3):  # 位置 5、6、7 仍在第 2 块内，无新增物理块（返回 ()）
        assert manager.allocate_slots(7, 1) == ()
    assert manager.block_table(7) == [1, 2]
    assert manager.allocate_slots(7, 1) == (3,)  # 第 9 个 Token 跨界 -> 返回增量第 3 块
    assert manager.block_table(7) == [1, 2, 3]
    assert manager.num_used_blocks == 3


def test_allocate_slots_failure_is_atomic():
    manager = KVCacheManager(block_size=2, num_blocks=4)  # 3 个可分配块
    assert manager.allocate_slots(0, 4) == (1, 2)  # 占 2 块，剩 1 块
    assert manager.allocate_slots(1, 4) is None  # 需要 2 块：失败返回 None 且不残留状态
    assert manager.num_used_blocks == 2
    with pytest.raises(KeyError):
        manager.block_table(1)
    assert manager.allocate_slots(0, 3) is None  # 增长到 7 Token 需 4 块 > 总量
    assert manager.block_table(0) == [1, 2]
    assert manager.allocate_slots(1, 2) == (3,)  # 剩下的 1 块仍可用


def test_free_returns_blocks_and_allows_reuse():
    manager = KVCacheManager(block_size=2, num_blocks=4)
    manager.allocate_slots(0, 4)
    manager.allocate_slots(1, 2)
    assert manager.num_used_blocks == 3

    manager.free(0)
    assert manager.num_used_blocks == 1
    with pytest.raises(KeyError):
        manager.block_table(0)
    assert manager.allocate_slots(2, 4) is not None
    assert sorted(manager.block_table(1) + manager.block_table(2)) == [1, 2, 3]


def _request(request_idx: int, prompt_len: int) -> Request:
    return Request(request_idx, tuple(range(1, prompt_len + 1)), 1)


def test_num_admissible_is_fcfs_prefix_bounded_by_free_blocks():
    manager = KVCacheManager(block_size=4, num_blocks=6)  # 5 个可分配块

    def num_admissible(
        prompt_lens: list[int], prefilling: Sequence[RequestState] = ()
    ) -> int:
        return manager.num_admissible(
            [RequestState(_request(i, n)) for i, n in enumerate(prompt_lens)],
            prefilling,
        )

    assert num_admissible([8, 4, 4]) == 3  # 2 + 1 + 1
    assert num_admissible([8, 12, 1]) == 2  # 2 + 3 恰好用尽 5 块，第三个放不下
    assert num_admissible([24, 4]) == 0  # 队首放不下则整体不入场（不越过队首，保持 FCFS）
    assert num_admissible([]) == 0
    # 在途 chunked prefill 请求（Prompt 12 = 3 块，已分配 4 Token = 1 块，剩余 4 空闲块）
    # 预留 2 块，剩余预算 4 - 2 = 2 块
    in_flight = RequestState(
        _request(99, 12), status=RequestStatus.RUNNING, cache_length=4
    )
    assert manager.allocate_slots(99, 4) is not None
    assert num_admissible([8, 8], [in_flight]) == 1
    # 模拟单遍调度 Step B 已追加第 2 块但 cache_length 尚未 commit：不得重复扣减，剩余预算
    # 仍为 3 - 1 = 2 块
    assert manager.allocate_slots(99, 4) is not None
    assert num_admissible([8, 8], [in_flight]) == 1
    manager.free(99)

    # 被抢占后等待重算的请求（Prompt 4 + 已生成 8 = 12 Token = 3 块）与新请求（8 Token = 2
    # 块）恰好填满 5 块
    preempted = RequestState(Request(10, (1, 2, 3, 4), 16))
    for tok in range(5, 13):
        preempted.append_token(tok, float(tok))
    preempted.mark_preempted()
    assert manager.num_admissible([preempted, RequestState(_request(11, 8))], ()) == 2
    assert manager.num_admissible([preempted, RequestState(_request(11, 12))], ()) == 1


def test_infer_num_blocks_in_pool_sums_the_longest_concurrent_requests():
    requests = [
        Request(0, (1,) * 5, 4),  # 峰值 5+4-1=8 Token
        Request(1, (1,) * 3, 2),  # 4
        Request(2, (1,) * 9, 1),  # 9
    ]
    # 并发 2：最长两个是 9 与 8 -> ceil(9/4)+ceil(8/4)=3+2；另加 null block
    assert infer_num_blocks_in_pool(requests, 2, 4) == 1 + 3 + 2
    # 并发不小于请求数：全部求和
    assert infer_num_blocks_in_pool(requests, 8, 4) == 1 + 3 + 2 + 1


def test_paged_cache_config_validates():
    assert PagedCacheConfig().block_size == 16 and PagedCacheConfig().num_blocks is None
    with pytest.raises(ValueError, match="block_size"):
        PagedCacheConfig(block_size=0)
    with pytest.raises(ValueError, match="num_blocks"):
        PagedCacheConfig(num_blocks=1)


def test_block_manager_tracks_cold_allocation_reuse_release_and_peak():
    manager = KVCacheManager(block_size=4, num_blocks=5)  # 4 个可用块：1, 2, 3, 4
    assert manager.stats.block_cold_allocation_count == 0
    assert manager.stats.block_reuse_count == 0
    assert manager.stats.block_release_count == 0
    assert manager.stats.peak_used_blocks == 0

    # 首次分配 2 块 (1, 2)
    assert manager.allocate_slots(0, 8) == (1, 2)
    assert manager.stats.block_cold_allocation_count == 2
    assert manager.stats.block_reuse_count == 0
    assert manager.stats.peak_used_blocks == 2

    # 释放请求 0
    manager.free(0)
    assert manager.stats.block_release_count == 2
    assert manager.num_used_blocks == 0

    # 再次分配 3 块（FIFO 先取冷块 3, 4，再复用热块；free 逆序释放，故先复用块 2）
    assert manager.allocate_slots(1, 12) == (3, 4, 2)
    assert manager.block_table(1) == [3, 4, 2]
    assert manager.stats.block_cold_allocation_count == 4
    assert manager.stats.block_reuse_count == 1
    assert manager.stats.peak_used_blocks == 3


def test_null_kv_cache_manager_contract():
    null_mgr = NULL_KV_CACHE_MANAGER
    assert isinstance(null_mgr, NullKVCacheManager) and isinstance(
        null_mgr, BaseKVCacheManager
    )
    states = [RequestState(_request(0, 100)), RequestState(_request(1, 200))]
    in_flight = [
        RequestState(_request(99, 64), status=RequestStatus.RUNNING, cache_length=8)
    ]
    assert null_mgr.num_admissible(states, in_flight) == 2
    assert null_mgr.get_computed_blocks(states[0]) == EMPTY_COMPUTED_BLOCKS
    assert null_mgr.get_computed_blocks(states[0]) == ComputedBlocks((), 0)
    assert null_mgr.record_prefix_cache_lookup(0, 100, 0) is None
    assert null_mgr.allocate_slots(0, 1000) == ()
    assert not hasattr(null_mgr, "block_table")
    assert (
        null_mgr.cache_blocks(RequestState(states[0].request, cache_length=100)) is None
    )
    assert null_mgr.record_block_utilization() is None
    assert null_mgr.free(0) is None
    assert (
        PhaseExclusiveIterationScheduler(
            EngineConfig(
                DenseCacheConfig(),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(max_running_requests=2),
            ),
            2,
        ).kv_cache_manager
        is null_mgr
    )
    with pytest.raises(AttributeError):
        null_mgr.extra = 1  # type: ignore[attr-defined]


def test_record_block_utilization_handles_partial_shared_and_lookahead_blocks():
    """验证 physical block 内部槽位利用率在普通半满块、prefix caching 共享块与
    lookahead 预留块下均精确且恒落在 [0.0, 1.0]。"""
    # 1. 普通半满块：req0 占 5 Token (2 块=8 槽)，req1 占 3 Token (1 块=4 槽) => 8/12
    mgr = KVCacheManager(block_size=4, num_blocks=16, is_prefix_caching_enabled=True)
    assert mgr.stats.mean_block_utilization == 0.0
    mgr.record_block_utilization()  # 空闲态不采样
    assert mgr.stats.mean_block_utilization == 0.0

    s0 = RequestState(Request(request_idx=0, token_ids=(1, 2, 3, 4, 5), max_new_tokens=4))
    assert mgr.allocate_slots(
        0, 5, local_computed_blocks=mgr.get_computed_blocks(s0)
    ) == (
        1,
        2,
    )
    s0.cache_length = 5
    mgr.cache_blocks(s0)  # block 1 (tokens 1,2,3,4) 登记为 cached block

    # req1 命中 block 1（共享 4 Token），私有尾块放 1 Token => 总物理块 3 (12 槽)，
    # 空槽 = (8 - 5) + (8 - 5) = 6，有效物理槽 = 12 - 6 = 6 => 0.5（绝不因共享 > 1.0）
    s1 = RequestState(Request(request_idx=1, token_ids=(1, 2, 3, 4, 9), max_new_tokens=4))
    computed = mgr.get_computed_blocks(s1)
    assert computed.num_tokens == 4
    assert mgr.allocate_slots(1, 1, local_computed_blocks=computed) == (3,)
    assert mgr.num_used_blocks == 3
    mgr.record_block_utilization()
    assert mgr.stats.mean_block_utilization == pytest.approx(6 / 12)

    # 2. 追加 lookahead 预留空块：req1 多预留 4 槽 => 总物理块 4 (16 槽)，有效仍 6 => 6/16
    assert mgr.allocate_slots(1, 0, num_lookahead_tokens=4) == (4,)
    assert mgr.num_used_blocks == 4
    mgr.record_block_utilization()
    assert mgr.stats.mean_block_utilization == pytest.approx((6 / 12 + 6 / 16) / 2)

    # 3. 释放后 reset_stats 清零内部利用率累计
    mgr.free(0)
    mgr.free(1)
    mgr.reset_stats()
    assert mgr.stats.mean_block_utilization == 0.0
