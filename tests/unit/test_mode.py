"""EngineConfig 与 FeatureFlag / KVCacheConfig / BatchingMethod / SchedulerConfig 的单元测试。"""

import pytest

from mini_infra.core import (
    ChunkedPrefillConfig,
    DenseCacheConfig,
    NoCacheConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    TokenBudgetConfig,
    batching_policy_from_str,
    kv_cache_config_from_str,
    parse_batching_policy_kind,
    parse_kv_cache_kind,
    scheduler_config_from_str,
)
from mini_infra.engine.config import (
    BatchingMethod,
    EngineConfig,
    FeatureFlag,
    validate_engine_config,
)


def test_feature_flag():
    assert FeatureFlag.from_str("placeholder") == FeatureFlag.PLACEHOLDER
    assert FeatureFlag.from_str(FeatureFlag.PLACEHOLDER) == FeatureFlag.PLACEHOLDER
    assert str(FeatureFlag.PLACEHOLDER) == "placeholder"

    with pytest.raises(ValueError, match="未知特性标志"):
        FeatureFlag.from_str("nonexistent-feature")


def test_kv_cache_kind_and_config_from_str():
    assert parse_kv_cache_kind(None) == "none"
    assert parse_kv_cache_kind("none") == "none"
    assert parse_kv_cache_kind("dense-kv-cache") == "dense-kv-cache"
    assert parse_kv_cache_kind("paged-kv-cache") == "paged-kv-cache"
    assert kv_cache_config_from_str(None) == NoCacheConfig()
    assert kv_cache_config_from_str("dense-kv-cache") == DenseCacheConfig()
    assert kv_cache_config_from_str("paged-kv-cache") == PagedCacheConfig()
    assert kv_cache_config_from_str(
        "paged-kv-cache", block_size=8, num_blocks=32
    ) == PagedCacheConfig(8, 32)

    with pytest.raises(ValueError, match="未知 KV Cache 策略"):
        parse_kv_cache_kind("unknown-kv-cache")


def test_batching_method():
    assert BatchingMethod.from_str(None) == BatchingMethod.NONE
    assert BatchingMethod.from_str("none") == BatchingMethod.NONE
    assert BatchingMethod.from_str("fixed-batching") == BatchingMethod.FIXED
    assert BatchingMethod.from_str("continuous-batching") == BatchingMethod.CONTINUOUS
    assert BatchingMethod.from_str(BatchingMethod.FIXED) == BatchingMethod.FIXED
    assert str(BatchingMethod.FIXED) == "fixed-batching"

    with pytest.raises(ValueError, match="未知批处理策略"):
        BatchingMethod.from_str("unknown-batching")


def test_engine_config_default():
    cfg = EngineConfig()
    assert not cfg.flags
    assert cfg.kv_cache_config == NoCacheConfig()
    assert cfg.batching_method == BatchingMethod.NONE
    assert cfg.scheduler_config == SchedulerConfig(batching_policy=PrefillFirstConfig())
    assert cfg.scheduler_config.max_running_requests is None
    assert not cfg.has_kv_cache
    assert not cfg.is_batch
    assert str(cfg) == "no-cache"


def test_engine_config_with_flag():
    cfg = EngineConfig().with_flag(FeatureFlag.PLACEHOLDER, True)
    assert FeatureFlag.PLACEHOLDER in cfg.flags
    assert str(cfg) == "placeholder+no-cache"

    assert (
        FeatureFlag.PLACEHOLDER not in cfg.with_flag(FeatureFlag.PLACEHOLDER, False).flags
    )


def test_engine_config_with_cudagraph():
    base = EngineConfig(PagedCacheConfig(), batching_method=BatchingMethod.CONTINUOUS)
    assert not base.is_cudagraph_enabled
    enabled = base.with_cudagraph(True)
    assert enabled.is_cudagraph_enabled
    assert str(enabled) == "paged-kv-cache(block_size=16)+continuous-batching+cuda-graph"
    assert enabled.with_cudagraph(False) == base


def test_engine_config_with_kv_cache_config():
    cfg = EngineConfig(batching_method=BatchingMethod.FIXED)
    dense = cfg.with_kv_cache_config(DenseCacheConfig())
    assert dense.has_kv_cache
    assert dense.kv_cache_config == DenseCacheConfig()
    assert str(dense) == "dense-kv-cache+fixed-batching"

    paged = dense.with_kv_cache_config(PagedCacheConfig(block_size=8))
    assert paged.has_kv_cache
    assert paged.kv_cache_config == PagedCacheConfig(block_size=8)
    assert str(paged) == "paged-kv-cache(block_size=8)+fixed-batching"


def test_engine_config_with_batching_method_and_max_running():
    cfg = EngineConfig(
        DenseCacheConfig(),
        scheduler_config=SchedulerConfig(max_running_requests=4),
    )
    cfg_fixed = cfg.with_batching_method(BatchingMethod.FIXED)
    assert cfg_fixed.is_batch
    assert cfg_fixed.batching_method == BatchingMethod.FIXED
    assert cfg_fixed.scheduler_config.max_running_requests == 4
    assert str(cfg_fixed) == "dense-kv-cache+fixed-batching+mrr=4"

    with pytest.raises(ValueError, match="max_running_requests 必须大于 0"):
        SchedulerConfig(max_running_requests=0)


def test_engine_config_paged_block_size_inequality():
    paged_8 = EngineConfig(
        PagedCacheConfig(block_size=8),
        batching_method=BatchingMethod.CONTINUOUS,
    )
    paged_16 = EngineConfig(
        PagedCacheConfig(block_size=16, num_blocks=64),
        batching_method=BatchingMethod.CONTINUOUS,
    )
    assert paged_8 != paged_16
    assert str(paged_8) == "paged-kv-cache(block_size=8)+continuous-batching"
    assert (
        str(paged_16) == "paged-kv-cache(block_size=16,num_blocks=64)+continuous-batching"
    )
    assert paged_8.with_kv_cache_config(DenseCacheConfig()) == EngineConfig(
        DenseCacheConfig(), batching_method=BatchingMethod.CONTINUOUS
    )


def test_validate_engine_config():
    validate_engine_config(
        EngineConfig(PagedCacheConfig(), batching_method=BatchingMethod.CONTINUOUS)
    )
    with pytest.raises(ValueError, match="paged-kv-cache 仅支持"):
        validate_engine_config(
            EngineConfig(PagedCacheConfig(), batching_method=BatchingMethod.NONE)
        )
    with pytest.raises(ValueError, match="continuous-batching 依赖 KV Cache"):
        validate_engine_config(
            EngineConfig(NoCacheConfig(), batching_method=BatchingMethod.CONTINUOUS)
        )
    paged_cuda_graph = EngineConfig(
        PagedCacheConfig(),
        batching_method=BatchingMethod.CONTINUOUS,
        is_cudagraph_enabled=True,
    )
    validate_engine_config(paged_cuda_graph)
    with pytest.raises(ValueError, match="cuda-graph 仅支持 paged-kv-cache"):
        validate_engine_config(paged_cuda_graph.with_kv_cache_config(DenseCacheConfig()))


def test_batching_policy_kind_and_config_from_str():
    assert parse_batching_policy_kind(None) == "prefill-first"
    assert parse_batching_policy_kind("prefill-first") == "prefill-first"
    assert parse_batching_policy_kind("token-budget") == "token-budget"
    assert batching_policy_from_str(None) == PrefillFirstConfig()
    assert (
        batching_policy_from_str("prefill-first", token_budget=64) == PrefillFirstConfig()
    )
    assert batching_policy_from_str("token-budget", token_budget=64) == TokenBudgetConfig(
        64
    )
    assert scheduler_config_from_str(None) == SchedulerConfig(
        batching_policy=PrefillFirstConfig()
    )
    assert scheduler_config_from_str("prefill-first", token_budget=64) == SchedulerConfig(
        batching_policy=PrefillFirstConfig()
    )
    assert scheduler_config_from_str("token-budget", token_budget=64) == SchedulerConfig(
        batching_policy=TokenBudgetConfig(64)
    )
    assert scheduler_config_from_str(
        "token-budget", max_running_requests=4, token_budget=64
    ) == SchedulerConfig(max_running_requests=4, batching_policy=TokenBudgetConfig(64))
    assert str(PrefillFirstConfig()) == "prefill-first"
    assert str(TokenBudgetConfig(2048)) == "token-budget(token_budget=2048)"
    assert str(SchedulerConfig()) == "prefill-first"
    assert str(SchedulerConfig(max_running_requests=4)) == "mrr=4+prefill-first"
    assert (
        str(SchedulerConfig(batching_policy=TokenBudgetConfig(2048)))
        == "token-budget(token_budget=2048)"
    )
    assert (
        str(
            SchedulerConfig(
                max_running_requests=4, batching_policy=TokenBudgetConfig(2048)
            )
        )
        == "mrr=4+token-budget(token_budget=2048)"
    )

    with pytest.raises(ValueError, match="未知 batching policy"):
        parse_batching_policy_kind("budgeted")
    with pytest.raises(ValueError, match="必须指定 token_budget"):
        scheduler_config_from_str("token-budget")
    with pytest.raises(ValueError, match="token_budget 必须大于 0"):
        TokenBudgetConfig(0)


def test_engine_config_with_scheduler_config():
    base = EngineConfig(
        DenseCacheConfig(),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=4),
    )
    budgeted = base.with_batching_policy(TokenBudgetConfig(256))
    assert budgeted.scheduler_config == SchedulerConfig(
        max_running_requests=4, batching_policy=TokenBudgetConfig(256)
    )
    assert budgeted != base
    # 默认 prefill-first 不进入标识，保证历史 Record 的 engine_config 字符串不变
    assert str(base) == "dense-kv-cache+continuous-batching+mrr=4"
    assert (
        str(budgeted)
        == "dense-kv-cache+continuous-batching+mrr=4+token-budget(token_budget=256)"
    )
    assert budgeted.with_batching_policy(PrefillFirstConfig()) == base

    # 其他 with_* 方法保留 scheduler_config
    expected_sched = SchedulerConfig(
        max_running_requests=4, batching_policy=TokenBudgetConfig(256)
    )
    assert budgeted.with_flag(FeatureFlag.PLACEHOLDER).scheduler_config == expected_sched
    assert (
        budgeted.with_kv_cache_config(PagedCacheConfig()).scheduler_config
        == expected_sched
    )
    assert (
        budgeted.with_batching_method(BatchingMethod.FIXED).scheduler_config
        == expected_sched
    )
    assert budgeted.with_max_running_requests(8).scheduler_config == SchedulerConfig(
        max_running_requests=8,
        batching_policy=TokenBudgetConfig(256),
    )
    assert base.with_scheduler_config(expected_sched) == budgeted


def test_validate_engine_config_scheduler_rules():
    continuous = EngineConfig(
        DenseCacheConfig(), batching_method=BatchingMethod.CONTINUOUS
    )
    validate_engine_config(continuous.with_batching_policy(TokenBudgetConfig(1)))
    validate_engine_config(
        EngineConfig(
            PagedCacheConfig(),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=4, batching_policy=TokenBudgetConfig(4)
            ),
        )
    )
    for method in (BatchingMethod.FIXED, BatchingMethod.NONE):
        with pytest.raises(
            ValueError, match="token-budget 组批策略仅支持 continuous-batching"
        ):
            validate_engine_config(
                EngineConfig(
                    DenseCacheConfig(),
                    batching_method=method,
                    scheduler_config=SchedulerConfig(
                        batching_policy=TokenBudgetConfig(8)
                    ),
                )
            )
    with pytest.raises(ValueError, match="不能小于 max_running_requests"):
        validate_engine_config(
            EngineConfig(
                DenseCacheConfig(),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(
                    max_running_requests=8, batching_policy=TokenBudgetConfig(7)
                ),
            )
        )
    # prefill-first 不受任何调度规则约束
    validate_engine_config(
        EngineConfig(
            DenseCacheConfig(),
            batching_method=BatchingMethod.FIXED,
            scheduler_config=SchedulerConfig(
                max_running_requests=1, batching_policy=PrefillFirstConfig()
            ),
        )
    )


def test_chunked_prefill_policy_kind_config_and_str():
    assert parse_batching_policy_kind("chunked-prefill") == "chunked-prefill"
    assert batching_policy_from_str(
        "chunked-prefill", token_budget=64
    ) == ChunkedPrefillConfig(64)
    assert scheduler_config_from_str(
        "chunked-prefill", max_running_requests=4, token_budget=64
    ) == SchedulerConfig(max_running_requests=4, batching_policy=ChunkedPrefillConfig(64))
    assert str(ChunkedPrefillConfig(64)) == "chunked-prefill(token_budget=64)"
    with pytest.raises(ValueError, match="chunked-prefill 组批策略必须指定 token_budget"):
        scheduler_config_from_str("chunked-prefill")

    config = EngineConfig(
        PagedCacheConfig(),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=4, batching_policy=ChunkedPrefillConfig(256)
        ),
    )
    assert (
        str(config)
        == "paged-kv-cache(block_size=16)+continuous-batching+mrr=4+chunked-prefill(token_budget=256)"
    )


def test_validate_engine_config_chunked_prefill_rules():
    policy = ChunkedPrefillConfig(8)
    paged = EngineConfig(PagedCacheConfig(), batching_method=BatchingMethod.CONTINUOUS)
    validate_engine_config(paged.with_batching_policy(policy))
    validate_engine_config(
        paged.with_max_running_requests(8).with_batching_policy(policy)
    )  # 预算恰等于并发上限

    with pytest.raises(ValueError, match="chunked-prefill 组批策略仅支持 paged-kv-cache"):
        validate_engine_config(
            paged.with_kv_cache_config(DenseCacheConfig()).with_batching_policy(policy)
        )
    with pytest.raises(
        ValueError, match="chunked-prefill 组批策略仅支持 continuous-batching"
    ):
        validate_engine_config(
            paged.with_batching_method(BatchingMethod.FIXED).with_batching_policy(policy)
        )
    with pytest.raises(ValueError, match="不能小于 max_running_requests"):
        validate_engine_config(
            paged.with_max_running_requests(9).with_batching_policy(policy)
        )


def test_ragged_batch_policy_kind_config_and_str():
    assert parse_batching_policy_kind("ragged-batch") == "ragged-batch"
    assert batching_policy_from_str("ragged-batch", token_budget=64) == RaggedBatchConfig(
        64
    )
    assert scheduler_config_from_str(
        "ragged-batch", max_running_requests=4, token_budget=64
    ) == SchedulerConfig(max_running_requests=4, batching_policy=RaggedBatchConfig(64))
    assert str(RaggedBatchConfig(64)) == "ragged-batch(token_budget=64)"
    with pytest.raises(ValueError, match="ragged-batch 组批策略必须指定 token_budget"):
        scheduler_config_from_str("ragged-batch")

    config = EngineConfig(
        PagedCacheConfig(),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=4, batching_policy=RaggedBatchConfig(256)
        ),
    )
    assert (
        str(config)
        == "paged-kv-cache(block_size=16)+continuous-batching+mrr=4+ragged-batch(token_budget=256)"
    )


def test_validate_engine_config_ragged_batch_rules():
    policy = RaggedBatchConfig(8)
    paged = EngineConfig(PagedCacheConfig(), batching_method=BatchingMethod.CONTINUOUS)
    validate_engine_config(paged.with_batching_policy(policy))
    validate_engine_config(
        paged.with_max_running_requests(8).with_batching_policy(policy)
    )

    with pytest.raises(ValueError, match="ragged-batch 组批策略仅支持 paged-kv-cache"):
        validate_engine_config(
            paged.with_kv_cache_config(DenseCacheConfig()).with_batching_policy(policy)
        )
    with pytest.raises(
        ValueError, match="ragged-batch 组批策略仅支持 continuous-batching"
    ):
        validate_engine_config(
            paged.with_batching_method(BatchingMethod.FIXED).with_batching_policy(policy)
        )
    with pytest.raises(ValueError, match="不能小于 max_running_requests"):
        validate_engine_config(
            paged.with_max_running_requests(9).with_batching_policy(policy)
        )
