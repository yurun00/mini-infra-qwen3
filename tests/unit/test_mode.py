"""EngineConfig 与 KVCacheConfig / BatchingMethod / SchedulerConfig 的单元测试。"""

from dataclasses import FrozenInstanceError, replace

import pytest

import mini_infra
from mini_infra.config import (
    EVICTION_POLICIES,
    BatchingMethod,
    ChunkedPrefillConfig,
    CudaGraphMode,
    DenseCacheConfig,
    EngineConfig,
    KVOffloadingConfig,
    NoCacheConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    SpeculativeConfig,
    TokenBudgetConfig,
    batching_policy_from_str,
    kv_cache_config_from_str,
    parse_batching_policy_kind,
    parse_kv_cache_kind,
    scheduler_config_from_str,
)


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
    assert cfg.cudagraph_mode is CudaGraphMode.NONE
    assert cfg.kv_cache_config == NoCacheConfig()
    assert cfg.batching_method == BatchingMethod.NONE
    assert cfg.scheduler_config == SchedulerConfig(batching_policy=PrefillFirstConfig())
    assert cfg.scheduler_config.max_running_requests is None
    assert cfg.speculative_config is None
    assert cfg.kv_offloading_config is None
    assert not cfg.has_kv_cache
    assert not cfg.is_batch
    assert str(cfg) == "no-cache"


def test_engine_config_cudagraph_mode_replace_and_str():
    base = EngineConfig(PagedCacheConfig(), batching_method=BatchingMethod.CONTINUOUS)
    assert base.cudagraph_mode is CudaGraphMode.NONE
    full = replace(base, cudagraph_mode=CudaGraphMode.FULL_DECODE)
    assert full.cudagraph_mode is CudaGraphMode.FULL_DECODE
    assert (
        str(full)
        == "paged-kv-cache(block_size=16)+continuous-batching+cuda-graph(full-decode)"
    )
    pw = replace(base, cudagraph_mode=CudaGraphMode.PIECEWISE)
    assert (
        str(pw)
        == "paged-kv-cache(block_size=16)+continuous-batching+cuda-graph(piecewise)"
    )
    fap = replace(base, cudagraph_mode=CudaGraphMode.FULL_AND_PIECEWISE)
    assert (
        str(fap)
        == "paged-kv-cache(block_size=16)+continuous-batching+cuda-graph(full-and-piecewise)"
    )
    assert replace(full, cudagraph_mode=CudaGraphMode.NONE) == base


def test_engine_config_kv_cache_replace():
    cfg = EngineConfig(batching_method=BatchingMethod.FIXED)
    dense = replace(cfg, kv_cache_config=DenseCacheConfig())
    assert dense.has_kv_cache
    assert dense.kv_cache_config == DenseCacheConfig()
    assert str(dense) == "dense-kv-cache+fixed-batching"

    paged = replace(dense, kv_cache_config=PagedCacheConfig(block_size=8))
    assert paged.has_kv_cache
    assert paged.kv_cache_config == PagedCacheConfig(block_size=8)
    assert str(paged) == "paged-kv-cache(block_size=8)+fixed-batching"


def test_engine_config_batching_method_and_max_running():
    cfg = EngineConfig(
        DenseCacheConfig(),
        scheduler_config=SchedulerConfig(max_running_requests=4),
    )
    cfg_fixed = replace(cfg, batching_method=BatchingMethod.FIXED)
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
    assert replace(paged_8, kv_cache_config=DenseCacheConfig()) == EngineConfig(
        DenseCacheConfig(), batching_method=BatchingMethod.CONTINUOUS
    )


def test_engine_config_post_init_validation():
    EngineConfig(PagedCacheConfig(), batching_method=BatchingMethod.CONTINUOUS)
    with pytest.raises(ValueError, match="paged-kv-cache 仅支持"):
        EngineConfig(PagedCacheConfig(), batching_method=BatchingMethod.NONE)
    with pytest.raises(ValueError, match="continuous-batching 依赖 KV Cache"):
        EngineConfig(NoCacheConfig(), batching_method=BatchingMethod.CONTINUOUS)

    paged_cuda_graph = EngineConfig(
        PagedCacheConfig(),
        batching_method=BatchingMethod.CONTINUOUS,
        cudagraph_mode=CudaGraphMode.FULL_DECODE,
    )
    with pytest.raises(ValueError, match="cuda-graph 仅支持 paged-kv-cache"):
        replace(paged_cuda_graph, kv_cache_config=DenseCacheConfig())

    # 单字段类型与值域自校验
    with pytest.raises(ValueError, match="未知 attention backend"):
        EngineConfig(attention_backend="sdpa")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cudagraph_mode 必须为 CudaGraphMode"):
        EngineConfig(
            PagedCacheConfig(),
            batching_method=BatchingMethod.CONTINUOUS,
            cudagraph_mode="full-decode",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="batching_method 必须为 BatchingMethod"):
        EngineConfig(batching_method="fixed-batching")  # type: ignore[arg-type]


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


def test_engine_config_scheduler_config_replace_and_str():
    base = EngineConfig(
        DenseCacheConfig(),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=4),
    )
    budgeted = replace(
        base,
        scheduler_config=replace(
            base.scheduler_config, batching_policy=TokenBudgetConfig(256)
        ),
    )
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
    assert (
        replace(
            budgeted,
            scheduler_config=replace(
                budgeted.scheduler_config, batching_policy=PrefillFirstConfig()
            ),
        )
        == base
    )

    # 合法替换其他维度时保留 scheduler_config
    expected_sched = SchedulerConfig(
        max_running_requests=4, batching_policy=TokenBudgetConfig(256)
    )
    paged_budgeted = replace(budgeted, kv_cache_config=PagedCacheConfig())
    assert paged_budgeted.scheduler_config == expected_sched
    assert (
        replace(paged_budgeted, cudagraph_mode=CudaGraphMode.FULL_DECODE).scheduler_config
        == expected_sched
    )
    assert replace(
        budgeted,
        scheduler_config=replace(budgeted.scheduler_config, max_running_requests=8),
    ).scheduler_config == SchedulerConfig(
        max_running_requests=8,
        batching_policy=TokenBudgetConfig(256),
    )
    assert replace(base, scheduler_config=expected_sched) == budgeted


def test_engine_config_scheduler_rules():
    continuous = EngineConfig(
        DenseCacheConfig(), batching_method=BatchingMethod.CONTINUOUS
    )
    replace(
        continuous,
        scheduler_config=replace(
            continuous.scheduler_config, batching_policy=TokenBudgetConfig(1)
        ),
    )
    EngineConfig(
        PagedCacheConfig(),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=4, batching_policy=TokenBudgetConfig(4)
        ),
    )
    for method in (BatchingMethod.FIXED, BatchingMethod.NONE):
        with pytest.raises(
            ValueError, match="token-budget 组批策略仅支持 continuous-batching"
        ):
            EngineConfig(
                DenseCacheConfig(),
                batching_method=method,
                scheduler_config=SchedulerConfig(batching_policy=TokenBudgetConfig(8)),
            )
    with pytest.raises(ValueError, match="不能小于 max_running_requests"):
        SchedulerConfig(max_running_requests=8, batching_policy=TokenBudgetConfig(7))
    with pytest.raises(ValueError, match="不能小于 max_running_requests"):
        SchedulerConfig(max_running_requests=8, batching_policy=ChunkedPrefillConfig(7))
    with pytest.raises(ValueError, match="不能小于 max_running_requests"):
        SchedulerConfig(max_running_requests=8, batching_policy=RaggedBatchConfig(7))
    with pytest.raises(ValueError, match="不能小于 max_running_requests"):
        SchedulerConfig(max_running_requests=8, batching_policy=TokenBudgetConfig(7))
    with pytest.raises(ValueError, match="不能小于 max_running_requests"):
        SchedulerConfig(max_running_requests=8, batching_policy=ChunkedPrefillConfig(7))
    with pytest.raises(ValueError, match="不能小于 max_running_requests"):
        SchedulerConfig(max_running_requests=8, batching_policy=RaggedBatchConfig(7))
    with pytest.raises(ValueError, match="不能小于 max_running_requests"):
        EngineConfig(
            DenseCacheConfig(),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=8, batching_policy=TokenBudgetConfig(7)
            ),
        )
    # prefill-first 不受任何调度规则约束
    EngineConfig(
        DenseCacheConfig(),
        batching_method=BatchingMethod.FIXED,
        scheduler_config=SchedulerConfig(
            max_running_requests=1, batching_policy=PrefillFirstConfig()
        ),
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


def test_engine_config_chunked_prefill_rules():
    policy = ChunkedPrefillConfig(8)
    paged = EngineConfig(PagedCacheConfig(), batching_method=BatchingMethod.CONTINUOUS)
    replace(paged, scheduler_config=SchedulerConfig(batching_policy=policy))
    replace(
        paged,
        scheduler_config=SchedulerConfig(max_running_requests=8, batching_policy=policy),
    )  # 预算恰等于并发上限

    with pytest.raises(ValueError, match="chunked-prefill 组批策略仅支持 paged-kv-cache"):
        replace(
            paged,
            kv_cache_config=DenseCacheConfig(),
            scheduler_config=SchedulerConfig(batching_policy=policy),
        )
    with pytest.raises(
        ValueError, match="chunked-prefill 组批策略仅支持 continuous-batching"
    ):
        replace(
            paged,
            batching_method=BatchingMethod.FIXED,
            scheduler_config=SchedulerConfig(batching_policy=policy),
        )
    with pytest.raises(ValueError, match="不能小于 max_running_requests"):
        replace(
            paged,
            scheduler_config=SchedulerConfig(
                max_running_requests=9, batching_policy=policy
            ),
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


def test_engine_config_ragged_batch_rules():
    policy = RaggedBatchConfig(8)
    paged = EngineConfig(PagedCacheConfig(), batching_method=BatchingMethod.CONTINUOUS)
    replace(paged, scheduler_config=SchedulerConfig(batching_policy=policy))
    replace(
        paged,
        scheduler_config=SchedulerConfig(max_running_requests=8, batching_policy=policy),
    )

    with pytest.raises(ValueError, match="ragged-batch 组批策略仅支持 paged-kv-cache"):
        replace(
            paged,
            kv_cache_config=DenseCacheConfig(),
            scheduler_config=SchedulerConfig(batching_policy=policy),
        )
    with pytest.raises(
        ValueError, match="ragged-batch 组批策略仅支持 continuous-batching"
    ):
        replace(
            paged,
            batching_method=BatchingMethod.FIXED,
            scheduler_config=SchedulerConfig(batching_policy=policy),
        )
    with pytest.raises(ValueError, match="不能小于 max_running_requests"):
        replace(
            paged,
            scheduler_config=SchedulerConfig(
                max_running_requests=9, batching_policy=policy
            ),
        )


def test_kv_offloading_config_validation_and_str():
    assert EVICTION_POLICIES == ("lru",)
    assert mini_infra.KVOffloadingConfig is KVOffloadingConfig

    cfg = KVOffloadingConfig(num_cpu_blocks=64)
    assert cfg.num_cpu_blocks == 64
    assert cfg.sync_load_max_blocks == 0
    assert cfg.eviction_policy == "lru"
    assert str(cfg) == "kv-offload(cpu_blocks=64)"

    cfg_sync = KVOffloadingConfig(num_cpu_blocks=32, sync_load_max_blocks=4)
    assert cfg_sync.sync_load_max_blocks == 4
    assert str(cfg_sync) == "kv-offload(cpu_blocks=32,sync_load_max_blocks=4)"
    assert replace(cfg, num_cpu_blocks=32, sync_load_max_blocks=4) == cfg_sync

    with pytest.raises(FrozenInstanceError):
        cfg.num_cpu_blocks = 128  # type: ignore[misc]

    for bad_blocks in (0, -4):
        with pytest.raises(ValueError, match="num_cpu_blocks 必须大于 0"):
            KVOffloadingConfig(num_cpu_blocks=bad_blocks)
    for bad_type_blocks in (True, False, "64", 1.5):
        with pytest.raises(TypeError, match="num_cpu_blocks 必须为 int"):
            KVOffloadingConfig(num_cpu_blocks=bad_type_blocks)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="sync_load_max_blocks 不能小于 0"):
        KVOffloadingConfig(num_cpu_blocks=8, sync_load_max_blocks=-1)
    for bad_type_sync in (True, False, 1.5, "2"):
        with pytest.raises(TypeError, match="sync_load_max_blocks 必须为 int"):
            KVOffloadingConfig(
                num_cpu_blocks=8,
                sync_load_max_blocks=bad_type_sync,  # type: ignore[arg-type]
            )

    with pytest.raises(ValueError, match="未知 eviction_policy"):
        KVOffloadingConfig(num_cpu_blocks=8, eviction_policy="arc")  # type: ignore[arg-type]


def test_engine_config_kv_offloading_str_replace_and_rules():
    base = EngineConfig(
        PagedCacheConfig(is_prefix_caching_enabled=True),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=4, batching_policy=RaggedBatchConfig(64)
        ),
    )
    assert (
        str(base)
        == "paged-kv-cache(block_size=16,prefix_caching)+continuous-batching+mrr=4+ragged-batch(token_budget=64)"
    )

    offload_cfg = replace(base, kv_offloading_config=KVOffloadingConfig(32))
    assert offload_cfg.kv_offloading_config == KVOffloadingConfig(32)
    assert (
        str(offload_cfg)
        == "paged-kv-cache(block_size=16,prefix_caching)+continuous-batching+mrr=4+ragged-batch(token_budget=64)+kv-offload(cpu_blocks=32)"
    )
    assert replace(offload_cfg, kv_offloading_config=None) == base

    offload_sync_cfg = replace(
        base,
        kv_offloading_config=KVOffloadingConfig(32, sync_load_max_blocks=2),
        attention_backend="flash",
        cudagraph_mode=CudaGraphMode.FULL_AND_PIECEWISE,
    )
    assert (
        str(offload_sync_cfg)
        == "paged-kv-cache(block_size=16,prefix_caching)+continuous-batching+mrr=4+ragged-batch(token_budget=64)+flash-attention+cuda-graph(full-and-piecewise)+kv-offload(cpu_blocks=32,sync_load_max_blocks=2)"
    )

    with pytest.raises(
        TypeError, match="kv_offloading_config 必须为 KVOffloadingConfig 或 None"
    ):
        replace(base, kv_offloading_config="kv-offload(cpu_blocks=32)")  # type: ignore[arg-type]

    # 必须为 paged-kv-cache（含 Dense / NoCache 拒绝）
    with pytest.raises(ValueError, match="kv offloading 仅支持 paged-kv-cache"):
        EngineConfig(
            DenseCacheConfig(),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(batching_policy=PrefillFirstConfig()),
            kv_offloading_config=KVOffloadingConfig(16),
        )
    with pytest.raises(ValueError, match="kv offloading 仅支持 paged-kv-cache"):
        EngineConfig(
            NoCacheConfig(),
            batching_method=BatchingMethod.FIXED,
            scheduler_config=SchedulerConfig(batching_policy=PrefillFirstConfig()),
            kv_offloading_config=KVOffloadingConfig(16),
        )

    # 必须启用 prefix caching
    with pytest.raises(ValueError, match="kv offloading 依赖 prefix caching"):
        replace(
            offload_cfg,
            kv_cache_config=PagedCacheConfig(is_prefix_caching_enabled=False),
        )

    # 必须为 continuous-batching
    with pytest.raises(ValueError, match="kv offloading 仅支持 continuous-batching"):
        replace(offload_cfg, batching_method=BatchingMethod.FIXED)

    # 必须为 ragged-batch
    for invalid_policy in (
        PrefillFirstConfig(),
        TokenBudgetConfig(64),
        ChunkedPrefillConfig(64),
    ):
        with pytest.raises(
            ValueError, match="kv offloading 仅支持 ragged-batch 组批策略"
        ):
            replace(
                offload_cfg,
                scheduler_config=SchedulerConfig(batching_policy=invalid_policy),
            )

    # 暂不支持与 speculative decoding 同时启用
    with pytest.raises(
        ValueError, match="kv offloading 暂不支持与 speculative decoding 同时启用"
    ):
        replace(offload_cfg, speculative_config=SpeculativeConfig(2))
