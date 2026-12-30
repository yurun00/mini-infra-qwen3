"""Phase 2 单元测试：常驻可重入 EngineCore、KVCacheManager 复位与 run_case 复用
（纯 CPU）。"""

from __future__ import annotations

import pytest
import torch

from mini_infra.bench.cases import BenchmarkCase, WorkloadProfile
from mini_infra.bench.scheduler.run_case import run_case
from mini_infra.config import (
    BatchingMethod,
    EngineConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    SpeculativeConfig,
)
from mini_infra.core import (
    KVCacheManager,
    Request,
    make_requests,
)
from mini_infra.engine import (
    EngineCore,
    EngineLayout,
    create_engine_core,
)
from mini_infra.model import ModelConfig
from mini_infra.worker import ModelRunner, open_resource_pool


def test_engine_layout_validation():
    layout = EngineLayout(num_blocks=8, max_blocks_per_req=7, max_running_requests=2)
    assert layout.num_blocks == 8
    assert layout.max_blocks_per_req == 7
    assert layout.max_running_requests == 2

    with pytest.raises(ValueError, match="num_blocks 至少为 2"):
        EngineLayout(num_blocks=1, max_blocks_per_req=1, max_running_requests=1)
    with pytest.raises(ValueError, match="max_blocks_per_req 必须大于 0"):
        EngineLayout(num_blocks=4, max_blocks_per_req=0, max_running_requests=1)
    with pytest.raises(ValueError, match="不能超过可用物理块数"):
        EngineLayout(num_blocks=4, max_blocks_per_req=4, max_running_requests=1)
    with pytest.raises(ValueError, match="max_running_requests 必须大于 0"):
        EngineLayout(num_blocks=4, max_blocks_per_req=2, max_running_requests=0)


def test_kv_cache_manager_reset_stats_and_prefix_cache():
    mgr = KVCacheManager(block_size=4, num_blocks=8, is_prefix_caching_enabled=True)
    req = Request(0, (1, 2, 3, 4, 5), max_new_tokens=2)
    from mini_infra.core.request import RequestState

    state = RequestState(req)
    new_blocks = mgr.allocate_slots(
        0, 5, local_computed_blocks=mgr.get_computed_blocks(state)
    )
    assert new_blocks is not None and len(new_blocks) == 2
    state.cache_length = 4
    mgr.cache_blocks(state)
    assert mgr.block_pool.num_cached_blocks == 1

    # 存在活跃引用块时不可复位
    with pytest.raises(RuntimeError, match="活跃引用块"):
        mgr.reset_stats()
    with pytest.raises(RuntimeError, match="活跃引用块"):
        mgr.reset_prefix_cache()

    mgr.free(0)
    assert mgr.num_used_blocks == 0
    assert mgr.stats.block_cold_allocation_count == 2

    # 原地复位统计保持 BlockPool / FreeKVCacheBlockQueue 引用一致
    mgr.reset_stats()
    assert mgr.stats is mgr.block_pool.stats
    assert mgr.stats is mgr.block_pool.free_block_queue.stats
    assert mgr.stats.block_cold_allocation_count == 0
    assert mgr.stats.peak_used_blocks == 0
    assert mgr.block_pool.num_cached_blocks == 1

    mgr.reset_prefix_cache()
    assert mgr.block_pool.num_cached_blocks == 0
    assert all(b.block_hash is None for b in mgr.block_pool.blocks)


def test_resident_engine_core_multi_run_stats_prefix_cache_and_close(
    diverse_model_config: ModelConfig,
):
    config = EngineConfig(
        PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=1,
            batching_policy=RaggedBatchConfig(token_budget=16),
        ),
    )
    requests = make_requests([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 7, 8]], [4, 4])

    with create_engine_core(config, diverse_model_config, "cpu", requests) as engine:
        res_cold_1 = engine.run(requests, stop_on_eos=False)
        # 第二轮不清空 prefix cache：首条请求也命中前轮留下的 cached block
        res_warm = engine.run(
            requests, stop_on_eos=False, should_reset_prefix_cache=False
        )
        # 第三轮清空 prefix cache：冷启动命中数与首轮完全一致，统计不累加
        res_cold_2 = engine.run(
            requests, stop_on_eos=False, should_reset_prefix_cache=True
        )

        # 超出常驻 max_blocks_per_req 必须报错
        oversize = make_requests([[1] * 40], [10])
        with pytest.raises(ValueError, match="max_blocks_per_req"):
            engine.run(oversize, stop_on_eos=False)

    assert [s.token_ids for s in res_cold_1.sequences] == [
        s.token_ids for s in res_warm.sequences
    ]
    assert [s.token_ids for s in res_cold_1.sequences] == [
        s.token_ids for s in res_cold_2.sequences
    ]

    p1 = res_cold_1.memory.kv_cache.paged_cache
    pw = res_warm.memory.kv_cache.paged_cache
    p2 = res_cold_2.memory.kv_cache.paged_cache
    assert p1 is not None and pw is not None and p2 is not None
    assert pw.initial_prefix_cache_hit_tokens > p1.initial_prefix_cache_hit_tokens
    assert p2.initial_prefix_cache_hit_tokens == p1.initial_prefix_cache_hit_tokens
    assert p2.block_cold_allocation_count == p1.block_cold_allocation_count
    assert p2.block_release_count == p1.block_release_count
    assert p2.peak_used_blocks == p1.peak_used_blocks

    # close 后幂等且拒绝再次 run()，Worker / Runner 显存句柄已释放
    engine.close()
    assert engine.worker.model_runner._block_cache is None
    assert engine.worker.model_runner._input_batch is None
    with pytest.raises(RuntimeError, match="已关闭"):
        engine.run(requests, stop_on_eos=False)


def test_resident_engine_core_speculative_and_legacy_scheduler_reentry(
    diverse_model_config: ModelConfig,
    small_draft_model_config: ModelConfig,
):
    requests = make_requests([[2, 5, 8, 11, 14, 17]], [8])

    # 1. Speculative Decoding 连续多轮重入
    spec_cfg = EngineConfig(
        PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=1,
            batching_policy=RaggedBatchConfig(token_budget=16),
        ),
        speculative_config=SpeculativeConfig(
            num_speculative_tokens=3, model=small_draft_model_config.model
        ),
    )
    with (
        open_resource_pool(),
        create_engine_core(spec_cfg, diverse_model_config, "cpu", requests) as engine,
    ):
        r1 = engine.run(requests, stop_on_eos=False, should_reset_prefix_cache=True)
        r2 = engine.run(requests, stop_on_eos=False, should_reset_prefix_cache=True)
    assert [s.token_ids for s in r1.sequences] == [s.token_ids for s in r2.sequences]
    assert r1.speculative_metrics is not None and r2.speculative_metrics is not None
    assert (
        r1.speculative_metrics.num_accepted_tokens
        == r2.speculative_metrics.num_accepted_tokens
    )
    assert engine.worker.drafter is not None
    assert engine.worker.drafter.runner._block_cache is None

    # 2. PhaseExclusiveIterationScheduler（prefill-first）同样安全重入
    legacy_cfg = EngineConfig(
        PagedCacheConfig(block_size=4),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=1,
            batching_policy=PrefillFirstConfig(),
        ),
    )
    with create_engine_core(legacy_cfg, diverse_model_config, "cpu", requests) as engine:
        l1 = engine.run(requests, stop_on_eos=False)
        l2 = engine.run(requests, stop_on_eos=False)
    assert [s.token_ids for s in l1.sequences] == [s.token_ids for s in l2.sequences]


def test_run_case_paged_reuses_single_resident_engine_core(
    tiny_model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
):
    init_count = 0
    orig_init_runtime = EngineCore._init_runtime

    def _counted_init_runtime(self, *args, **kwargs):
        nonlocal init_count
        init_count += 1
        return orig_init_runtime(self, *args, **kwargs)

    kv_init_count = 0
    orig_kv_init = ModelRunner.initialize_kv_cache

    def _counted_kv_init(self, num_blocks: int):
        nonlocal kv_init_count
        kv_init_count += 1
        return orig_kv_init(self, num_blocks)

    monkeypatch.setattr(EngineCore, "_init_runtime", _counted_init_runtime)
    monkeypatch.setattr(ModelRunner, "initialize_kv_cache", _counted_kv_init)

    reqs = tuple(make_requests([[1, 2, 3, 4, 5], [1, 2, 3, 4, 6]], [3, 3]))
    case = BenchmarkCase(
        workload_profile=WorkloadProfile.from_requests("resident_case", reqs),
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
        scheduler_config=SchedulerConfig(
            max_running_requests=1,
            batching_policy=RaggedBatchConfig(token_budget=16),
        ),
        suite_name="test-resident",
        engine="scheduler",
    )

    res = run_case(
        tiny_model_config,
        torch.device("cpu"),
        case,
        warmup=2,
        repeats=3,
        requests=reqs,
    )
    assert init_count == 1
    assert kv_init_count == 1
    assert res.repeats == 3
    paged = res.memory.kv_cache.paged_cache
    assert paged is not None
    # 3 轮 repeat 均重置了 prefix cache，每轮首请求冷启动、次请求命中 4 个前缀 Token
    assert paged.initial_prefix_cache_hit_tokens == 3 * 4
    assert paged.block_cold_allocation_count > 0
