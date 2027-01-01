"""bench.scheduler.suites（YAML 声明 → BenchmarkSuite → BenchmarkCase）与用例层类型的单元
测试（CPU 可运行）。"""

import json

import pytest

from mini_infra.bench.cases import (
    BenchmarkCase,
    CaseDimension,
    CaseKey,
    RequestGroup,
    SyntheticPrompts,
    WorkloadProfile,
)
from mini_infra.bench.comparison import (
    Comparison,
    ComparisonMetric,
    ComparisonResult,
    MetricKind,
    compute_comparisons,
)
from mini_infra.bench.paths import SPECS_DIR
from mini_infra.bench.spec import get_suite_spec
from mini_infra.bench.suite import (
    BenchmarkSuite,
    get_all_benchmark_suites,
    get_benchmark_suite,
    list_benchmark_suite_names,
    load_benchmark_suite,
)
from mini_infra.config import (
    BatchingMethod,
    CudaGraphMode,
    DenseCacheConfig,
    EngineConfig,
    KVCacheConfig,
    NoCacheConfig,
    PagedCacheConfig,
    SchedulerConfig,
)

FIXED_VS_CONTINUOUS = [
    "fixed-vs-continuous-prefill-interference",
    "fixed-vs-continuous-staggered-arrivals",
    "fixed-vs-continuous-uniform-output-length",
    "fixed-vs-continuous-variable-output-length",
]


def test_scheduler_suites_registry():
    assert list_benchmark_suite_names("scheduler") == sorted(
        [
            "fixed-vs-continuous-variable-output-length",
            "fixed-vs-continuous-uniform-output-length",
            "fixed-vs-continuous-staggered-arrivals",
            "fixed-vs-continuous-prefill-interference",
            "dense-vs-paged-long-short-stress",
            "dense-vs-paged-length-ratio",
            "dense-vs-paged-block-size",
            "prefill-first-vs-token-budget-prefill-burst",
            "token-budget-vs-chunked-prefill-long-prompt",
            "token-budget-vs-chunked-prefill-short-control",
            "token-budget-vs-chunked-prefill-no-decode-control",
            "prefix-caching-disabled-vs-enabled-shared-prefix",
            "eager-vs-flash-chunked-prefill",
            "paged-eager-vs-paged-flash-varlen",
            "dense-flash-vs-paged-flash-varlen",
            "chunked-prefill-vs-ragged-batch",
            "chunked-prefill-vs-ragged-batch-pareto",
            "eager-vs-cuda-graph-decode-scaling",
            "eager-vs-cuda-graph-serving",
            "target-only-vs-speculative-draft-lengths",
            "kv-offloading-l1-eviction-l2-hit",
            "kv-offloading-sync-vs-async-load",
            "kv-offloading-preemption-capacity-pressure",
            "kv-offloading-cpu-capacity-lru-sweep",
            "concurrency-pareto-serving",
            "arrival-rate-slo-sweep",
        ]
    )
    suites = get_all_benchmark_suites("scheduler")
    assert len(suites) == 26
    for suite in suites:
        assert isinstance(suite, BenchmarkSuite)
        assert isinstance(suite.cases, tuple)
        assert len(suite) == len(suite.cases)
        assert list(suite) == list(suite.cases)
        assert get_benchmark_suite("scheduler", suite.name).name == suite.name

    with pytest.raises(ValueError, match="未知 scheduler suite"):
        get_benchmark_suite("scheduler", "non-existent")


def test_load_scheduler_suite_rejects_other_engine(tmp_path):
    path = tmp_path / "demo.yaml"
    path.write_text(
        "name: demo\nsystem: {engine_mode: lockstep, batching_method: fixed-batching, caching_spec: dense-kv-cache}\n"
        "workload: {id: w, count: 1, prompt_len: 8, output_len: 4}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="engine 必须是 scheduler"):
        load_benchmark_suite(path, expected_engine="scheduler")


@pytest.mark.parametrize("name", sorted(FIXED_VS_CONTINUOUS))
def test_fixed_vs_continuous_suites_expand_to_two_cases(name):
    suite = get_benchmark_suite("scheduler", name)
    assert suite.interleave == (CaseDimension.BATCHING_METHOD,)
    assert suite.comparison is not None
    configs = suite.engine_configs()
    assert [m.batching_method for m in configs] == [
        BatchingMethod.FIXED,
        BatchingMethod.CONTINUOUS,
    ]
    assert all(m.has_kv_cache for m in configs)

    cases = suite.cases
    assert len(cases) == 2
    assert all(isinstance(c, BenchmarkCase) and c.suite_name == name for c in cases)
    assert cases[0].workload_id == cases[1].workload_id
    assert cases[0].workload_profile == cases[1].workload_profile
    for case in cases:
        assert case.key == CaseKey(
            case.workload_id,
            caching_method=case.kv_cache_config.kind,
            batching_method=case.batching_method,
            max_running_requests=case.scheduler_config.max_running_requests,
        )


def test_variable_output_length_suite_specs():
    suite = get_benchmark_suite("scheduler", "fixed-vs-continuous-variable-output-length")
    specs = suite.cases[0].workload_profile.to_payload(vocab_size=1000)
    assert [len(s.token_ids) for s in specs] == [128] * 8
    assert [s.max_new_tokens for s in specs] == [8, 32] * 4
    assert {s.arrival_ms for s in specs} == {0.0}
    json.dumps(suite.to_dict())


def test_staggered_arrivals_suite_specs():
    suite = get_benchmark_suite("scheduler", "fixed-vs-continuous-staggered-arrivals")
    specs = suite.cases[0].workload_profile.to_payload(vocab_size=1000)
    assert [s.arrival_ms for s in specs] == [i * 150.0 for i in range(8)]


def test_prefill_interference_suite_specs_and_min_running_check(tmp_path):
    suite = get_benchmark_suite("scheduler", "fixed-vs-continuous-prefill-interference")
    specs = suite.cases[0].workload_profile.to_payload(vocab_size=1000)
    assert [len(s.token_ids) for s in specs] == [128, 128, 512]
    assert [s.max_new_tokens for s in specs] == [32, 32, 8]
    assert [s.arrival_ms for s in specs] == [0.0, 0.0, 250.0]

    spec = get_suite_spec("scheduler", "fixed-vs-continuous-prefill-interference")
    text = spec.path.read_text(encoding="utf-8")
    assert "min_max_running_requests: 3" in text
    base = SPECS_DIR / "ablation" / "scheduler" / "_bases" / "fixed_vs_continuous.yaml"
    path = tmp_path / "demo.yaml"
    path.write_text(
        f"name: demo\nextends: {base}\nsystem: {{scheduler_spec: {{max_running_requests: 2}}}}\n"
        "workload: {id: w, groups: [{count: 1, prompt_len: 8, output_len: 4}]}\n"
        "checks: [{min_max_running_requests: 3}]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="max_running_requests >= 3"):
        load_benchmark_suite(path, expected_engine="scheduler")


def test_dense_vs_paged_long_short_stress_suite():
    suite = get_benchmark_suite("scheduler", "dense-vs-paged-long-short-stress")
    assert suite.interleave == (
        CaseDimension.CACHING_METHOD,
        CaseDimension.BLOCK_SIZE,
    )
    assert suite.comparison is not None
    configs = suite.engine_configs()
    assert [m.kv_cache_config.kind for m in configs] == [
        "dense-kv-cache",
        "paged-kv-cache",
    ]
    assert all(m.batching_method == BatchingMethod.CONTINUOUS for m in configs)

    cases = suite.cases
    assert len(cases) == 2
    assert cases[0].workload_profile.num_total_requests == 17  # 7 + 1 + 9
    assert isinstance(cases[0].kv_cache_config, DenseCacheConfig)
    assert isinstance(cases[1].kv_cache_config, PagedCacheConfig)
    assert cases[1].kv_cache_config.block_size == 16

    p = cases[0].workload_profile
    assert isinstance(p.prompt_source, SyntheticPrompts)
    short_lens = p.prompt_source.prompt_lens[:7]
    short_budgets = p.output_budgets[:7]
    short_arrivals = p.arrival_ms[:7]
    assert all(
        plen == 128 and budget == 96 and arr == 0.0
        for plen, budget, arr in zip(short_lens, short_budgets, short_arrivals)
    )
    assert (p.prompt_source.prompt_lens[7], p.output_budgets[7], p.arrival_ms[7]) == (
        2048,
        8,
        200.0,
    )
    followups = list(
        zip(p.prompt_source.prompt_lens[8:], p.output_budgets[8:], p.arrival_ms[8:])
    )
    assert all(
        plen == 128 and budget == 64 and arr == 201.0 for plen, budget, arr in followups
    )

    data = suite.to_dict()
    json.dumps(data)
    assert data["name"] == "dense-vs-paged-long-short-stress"
    assert data["engine"] == "scheduler"
    assert data["spec"]["execution"]["interleave"] == [
        "caching_method",
        "block_size",
    ]


def test_dense_vs_paged_length_ratio_suite():
    suite = get_benchmark_suite("scheduler", "dense-vs-paged-length-ratio")
    cases = suite.cases
    assert [c.workload_id for c in cases] == [
        f"length_ratio_{n}" for n in (128, 512, 2048, 3072) for _ in range(2)
    ]
    assert [c.kv_cache_config.kind for c in cases] == [
        "dense-kv-cache",
        "paged-kv-cache",
    ] * 4
    for i, long_len in enumerate([128, 512, 2048, 3072]):
        dense_case, paged_case = cases[2 * i], cases[2 * i + 1]
        assert dense_case.workload_profile.prompt_source.prompt_lens[7] == long_len
        assert paged_case.workload_profile.prompt_source.prompt_lens[7] == long_len
        assert (
            isinstance(paged_case.kv_cache_config, PagedCacheConfig)
            and paged_case.kv_cache_config.block_size == 16
        )


def test_dense_vs_paged_block_size_suite():
    suite = get_benchmark_suite("scheduler", "dense-vs-paged-block-size")
    cases = suite.cases
    assert len(cases) == 5
    assert len(suite.engine_configs()) == 5
    assert all(c.workload_id == "block_size_sweep" for c in cases)
    assert cases[0].kv_cache_config.kind == "dense-kv-cache"
    assert isinstance(cases[0].kv_cache_config, DenseCacheConfig)
    for case, bs in zip(cases[1:], [8, 16, 32, 64]):
        assert case.kv_cache_config.kind == "paged-kv-cache"
        assert (
            isinstance(case.kv_cache_config, PagedCacheConfig)
            and case.kv_cache_config.block_size == bs
        )


def test_comparison_spec_from_yaml_is_typed():
    comparison = get_benchmark_suite("scheduler", "dense-vs-paged-block-size").comparison
    assert isinstance(comparison, Comparison)
    assert comparison.group_by == (CaseDimension.WORKLOAD_ID,)
    assert comparison.baseline == {CaseDimension.CACHING_METHOD: "dense-kv-cache"}
    assert [m._display_name for m in comparison.metrics] == [
        "makespan",
        "throughput",
        "KV-read",
        "pool",
    ]
    assert all(
        isinstance(m, ComparisonMetric) and isinstance(m.kind, MetricKind)
        for m in comparison.metrics
    )


def test_scheduler_suite_case_paged_validation():
    from mini_infra.core.request import Request

    req = Request(request_idx=0, token_ids=[1, 2], max_new_tokens=2, arrival_ms=0.0)
    paged_config = EngineConfig(
        PagedCacheConfig(block_size=16),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )

    # 1. workload_id 为空报错
    with pytest.raises(ValueError, match="workload_id 不能为空"):
        WorkloadProfile.from_requests("", (req,))

    # 2. PagedCacheConfig 通过 kv_cache_config 直接构建并派生 engine_config
    case_paged = BenchmarkCase(
        workload_profile=WorkloadProfile.from_requests("workload_0", (req,)),
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=16),
        scheduler_config=SchedulerConfig(max_running_requests=2),
        suite_name="test",
        engine="scheduler",
    )
    assert case_paged.workload_id == "workload_0"
    assert case_paged.engine_config == paged_config
    assert isinstance(case_paged.kv_cache_config, PagedCacheConfig)
    assert case_paged.kv_cache_config.block_size == 16
    assert case_paged.key == CaseKey(
        workload_id="workload_0",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=2,
        block_size=16,
    )


def test_compute_comparisons():
    from mini_infra.bench.cases import WorkloadProfile
    from mini_infra.bench.scheduler.format import (
        format_table,
    )
    from mini_infra.bench.scheduler.results import (
        SchedulerCaseResult,
    )
    from mini_infra.bench.stats import DistributionStats
    from mini_infra.core.block_manager import PagedCacheConfig
    from mini_infra.engine.metrics import (
        ExecutionMetrics,
        KVCacheProfile,
        MemoryProfile,
        PagedCacheProfile,
        ScheduleMetrics,
    )

    def dist(val: float) -> DistributionStats:
        return DistributionStats(
            median=val,
            mean=val,
            std=0.0,
            min=val,
            max=val,
            p90=val,
            p95=val,
            p99=val,
        )

    def make_case(
        kv_cfg: KVCacheConfig,
        makespan: float,
        tok_s: float,
        pool_mb: float,
        accessed_toks: int,
        wid: str = "workload_A",
        mrr: int = 8,
    ) -> SchedulerCaseResult:
        workload = WorkloadProfile(
            workload_id=wid,
            prompt_source=SyntheticPrompts(prompt_lens=(128,) * 8),
            output_budgets=(64,) * 8,
            arrival_ms=(0.0,) * 8,
        )
        paged_prof = (
            PagedCacheProfile(
                block_size=kv_cfg.block_size,
                bytes_per_block=4096,
                num_blocks=100,
                peak_used_blocks=50,
                block_cold_allocation_count=50,
                block_reuse_count=0,
                block_release_count=50,
            )
            if isinstance(kv_cfg, PagedCacheConfig)
            else None
        )
        mem = MemoryProfile(
            kv_cache=KVCacheProfile(
                peak_live_kv_cache_mb=pool_mb * 0.8,
                peak_kv_cache_pool_mb=pool_mb,
                accessed_kv_cache_tokens=accessed_toks,
                paged_cache=paged_prof,
            )
        )
        exec_metrics: ExecutionMetrics[DistributionStats] = ExecutionMetrics(
            e2e_wall_ms=dist(makespan),
            e2e_model_ms=dist(makespan * 0.9),
            throughput_tok_s=dist(tok_s),
            throughput_req_s=dist(10.0),
            effective_prompt_tok_s=dist(1000.0),
            padded_prompt_tok_s=dist(1000.0),
            total_throughput_tok_s=dist(tok_s * 3.0),
        )
        sched_metrics: ScheduleMetrics[DistributionStats] = ScheduleMetrics(
            request_count=8,
            max_running_requests=mrr,
            makespan_ms=dist(makespan),
            busy_ms=dist(makespan),
            cache_management_ms=dist(10.0),
            cache_management_fraction=dist(0.01),
            scheduler_ms=dist(0.5),
            queue_ms_p50=dist(0.0),
            queue_ms_p95=dist(0.0),
            queue_ms_p99=dist(0.0),
            initial_remote_kv_wait_ms_p50=dist(0.0),
            initial_remote_kv_wait_ms_p95=dist(0.0),
            initial_remote_kv_wait_ms_p99=dist(0.0),
            prefill_ms_p50=dist(20.0),
            prefill_ms_p95=dist(25.0),
            prefill_ms_p99=dist(28.0),
            ttft_ms_p50=dist(20.0),
            ttft_ms_p95=dist(25.0),
            ttft_ms_p99=dist(28.0),
            end_to_end_ms_p50=dist(makespan),
            end_to_end_ms_p95=dist(makespan),
            end_to_end_ms_p99=dist(makespan),
            decode_tpot_ms_p50=dist(10.0),
            decode_tpot_ms_p95=dist(12.0),
            decode_tpot_ms_p99=dist(13.0),
            itl_ms_p50=dist(10.0),
            itl_ms_p95=dist(12.0),
            itl_ms_p99=dist(14.0),
            itl_ms_max=dist(15.0),
            num_prefill_steps=dist(1.0),
            num_decode_steps=dist(63.0),
            num_mixed_steps=dist(0.0),
            max_consecutive_prefill_steps=dist(1.0),
            num_oversize_prefill_steps=dist(0.0),
            num_prefill_chunks=dist(8.0),
            max_prefill_step_tokens=dist(512.0),
            mean_prefill_step_tokens=dist(512.0),
            max_prefill_step_ms=dist(20.0),
            mean_decode_step_ms=dist(5.0),
            mean_mixed_step_ms=dist(0.0),
            host_submit_ms=dist(32.0),
            mean_decode_host_submit_ms=dist(0.3),
            mean_mixed_host_submit_ms=dist(0.0),
            num_computed_prompt_tokens=dist(1024.0),
            num_preemptions=dist(0.0),
            num_recomputed_tokens=dist(0.0),
            num_full_cudagraph_steps=dist(0.0),
            num_piecewise_cudagraph_steps=dist(0.0),
            num_eager_steps=dist(64.0),
            num_split_kv_decode_steps=dist(0.0),
        )
        key = CaseKey(
            workload_id=wid,
            caching_method=kv_cfg.kind,
            batching_method=BatchingMethod.CONTINUOUS,
            max_running_requests=mrr,
            block_size=kv_cfg.block_size
            if isinstance(kv_cfg, PagedCacheConfig)
            else None,
            num_blocks=kv_cfg.num_blocks
            if isinstance(kv_cfg, PagedCacheConfig)
            else None,
        )
        return SchedulerCaseResult(
            key=key,
            workload_profile=workload,
            metrics=exec_metrics,
            schedule_metrics=sched_metrics,
            memory=mem,
        )

    dense_case = make_case(
        DenseCacheConfig(),
        makespan=2000.0,
        tok_s=100.0,
        pool_mb=2000.0,
        accessed_toks=10000,
        wid="workload_A",
    )
    paged_16 = make_case(
        PagedCacheConfig(block_size=16),
        makespan=1600.0,
        tok_s=125.0,
        pool_mb=1000.0,
        accessed_toks=6000,
        wid="workload_A",
    )
    paged_32 = make_case(
        PagedCacheConfig(block_size=32),
        makespan=1500.0,
        tok_s=133.33,
        pool_mb=1200.0,
        accessed_toks=7000,
        wid="workload_A",
    )

    comparison = Comparison(
        group_by=(CaseDimension.WORKLOAD_ID,),
        baseline={CaseDimension.CACHING_METHOD: "dense-kv-cache"},
        metrics=(
            ComparisonMetric(
                "schedule_metrics.makespan_ms", MetricKind.SPEEDUP, "makespan"
            ),
            ComparisonMetric("metrics.throughput_tok_s", MetricKind.GAIN, "throughput"),
            ComparisonMetric(
                "memory.kv_cache.accessed_kv_cache_tokens",
                MetricKind.REDUCTION,
                "KV-read",
            ),
            ComparisonMetric(
                "memory.kv_cache.peak_kv_cache_pool_mb",
                MetricKind.REDUCTION,
                "pool",
            ),
        ),
    )

    cases = [dense_case, paged_16, paged_32]
    comparisons = compute_comparisons(cases, comparison)
    # 2 candidate cases * 4 metrics = 8 comparisons
    assert len(comparisons) == 8

    # 验证 paged_16 的 makespan speedup
    c0 = comparisons[0]
    assert isinstance(c0, ComparisonResult)
    assert c0.candidate_key == paged_16.key
    assert c0.baseline_key == dense_case.key
    assert c0.metric_name == "makespan"
    assert c0.kind == MetricKind.SPEEDUP
    assert c0.baseline_value == 2000.0
    assert c0.candidate_value == 1600.0
    assert c0._speedup == 1.25
    assert c0.ratio == 0.8
    assert c0.relative_delta == pytest.approx(-0.2)
    assert c0._formatted_value() == "speedup 1.25x"

    # 验证 paged_16 的 throughput gain
    c1 = comparisons[1]
    assert c1.metric_name == "throughput"
    assert c1.kind == MetricKind.GAIN
    assert c1.relative_delta == pytest.approx(0.25)
    assert c1._formatted_value() == "throughput +25.0%"

    # 验证 paged_16 的 KV-read reduction
    c2 = comparisons[2]
    assert c2.metric_name == "KV-read"
    assert c2.kind == MetricKind.REDUCTION
    assert c2.relative_delta == pytest.approx(-0.4)
    assert c2._formatted_value() == "KV-read -40.0%"

    # 验证 paged_16 的 pool reduction
    c3 = comparisons[3]
    assert c3.metric_name == "pool"
    assert c3.kind == MetricKind.REDUCTION
    assert c3.relative_delta == pytest.approx(-0.5)
    assert c3._formatted_value() == "pool -50.0%"

    # 验证 ComparisonResult.format_summary() 实例方法
    comp_line = c0.format_summary()
    assert "[wor_A]" in comp_line
    assert "paged+cb" in comp_line
    assert "speedup 1.25x" in comp_line

    # 验证 baseline 找不到时报错
    bad_spec_no_baseline = Comparison(
        group_by=(CaseDimension.WORKLOAD_ID,),
        baseline={CaseDimension.CACHING_METHOD: "none"},
        metrics=comparison.metrics,
    )
    with pytest.raises(ValueError, match="未找到符合 baseline 约束"):
        compute_comparisons(cases, bad_spec_no_baseline)

    # 验证 baseline 匹配多个时报错
    dup_dense = make_case(
        DenseCacheConfig(),
        makespan=1900.0,
        tok_s=105.0,
        pool_mb=2000.0,
        accessed_toks=10000,
        wid="workload_A",
        mrr=16,
    )
    with pytest.raises(ValueError, match="找到多个符合 baseline 约束"):
        compute_comparisons([dense_case, dup_dense, paged_16], comparison)

    # 验证 SchedulerCaseResult.format_summary() 与 format_table
    summary_str = paged_16.format_summary()
    assert "[wor_A]" in summary_str
    assert "paged+cb" in summary_str
    assert "pool 1000.0 MB" in summary_str

    full_csv = format_table(cases, suite_name="test-suite")
    assert "tes-sui" in full_csv
    assert "wor_A" in full_csv
    assert "dense+cb" in full_csv
    assert "paged+cb" in full_csv
    assert "1000.00" in full_csv


def test_format_table_abbreviations():
    from mini_infra.bench.cases import CaseKey
    from mini_infra.bench.scheduler.format import _abbreviate_suite_name

    def wid_abbr(wid: str) -> str:
        return CaseKey(
            wid,
            caching_method="dense-kv-cache",
            batching_method=BatchingMethod.CONTINUOUS,
            max_running_requests=16,
        ).abbreviated_workload_id

    def cfg_abbr(cfg: EngineConfig) -> str:
        return CaseKey(
            "w",
            caching_method=cfg.kv_cache_config.kind,
            batching_method=cfg.batching_method,
            max_running_requests=16,
        ).abbreviated_engine_config

    assert wid_abbr("variable_output_length") == "var_out_len"
    assert wid_abbr("uniform_output_length") == "uni_out_len"
    assert wid_abbr("staggered_arrivals") == "sta_arr"
    assert wid_abbr("prefill_interference") == "pre_int"
    assert wid_abbr("long_short_stress") == "lon_sho_str"
    assert wid_abbr("length_ratio_128") == "len_rat_128"
    assert wid_abbr("block_size_sweep") == "blo_siz_swe"
    assert wid_abbr("workload_A") == "wor_A"
    assert wid_abbr("") == ""

    assert (
        _abbreviate_suite_name("dense-vs-paged-long-short-stress")
        == "den-vs-pag-lon-sho-str"
    )
    assert _abbreviate_suite_name("dense-vs-paged-throughput") == "den-vs-pag-thr"
    assert _abbreviate_suite_name("test-suite") == "tes-sui"
    assert _abbreviate_suite_name("custom") == "cus"
    assert _abbreviate_suite_name("") == ""

    assert (
        cfg_abbr(
            EngineConfig(DenseCacheConfig(), batching_method=BatchingMethod.CONTINUOUS)
        )
        == "dense+cb"
    )
    assert (
        cfg_abbr(EngineConfig(DenseCacheConfig(), batching_method=BatchingMethod.FIXED))
        == "dense+fb"
    )
    assert (
        cfg_abbr(
            EngineConfig(PagedCacheConfig(), batching_method=BatchingMethod.CONTINUOUS)
        )
        == "paged+cb"
    )
    assert cfg_abbr(EngineConfig(NoCacheConfig())) == "nocache"

    dense_key = CaseKey(
        "variable_output_length",
        caching_method="dense-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=16,
    )
    assert dense_key.abbreviated_display_name == "[var_out_len] | dense+cb | mrr=16"

    paged_key = CaseKey(
        "long_short_stress",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=16,
        block_size=16,
        num_blocks=64,
    )
    assert (
        paged_key.abbreviated_display_name
        == "[lon_sho_str] | paged+cb | mrr=16 | block=16 | num_blocks=64"
    )
    paged_key_large = CaseKey(
        "long_short_stress",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=16,
        block_size=16,
        num_blocks=128,
    )
    assert paged_key.abbreviated_display_name != paged_key_large.abbreviated_display_name

    full_pw_key = CaseKey(
        "w",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=4,
        block_size=16,
        prefix_caching=True,
        batching_policy="ragged-batch",
        token_budget=256,
        attention_backend="flash",
        cudagraph_mode=CudaGraphMode.FULL_AND_PIECEWISE,
        kv_offload_cpu_blocks=64,
        kv_offload_sync_load_max_blocks=4,
    )
    assert (
        full_pw_key.abbreviated_engine_config
        == "paged+pc+cb+ragged+flash+cg(f+p)+offload"
    )
    assert full_pw_key.abbreviated_param_tags == (
        "mrr=4",
        "block=16",
        "budget=256",
        "offload_cpu=64",
        "sync_max=4",
    )


def test_chunked_prefill_builtin_suites_and_negative_controls():
    """验证 token-budget vs chunked-prefill 主实验与双负对照套件的展开与对比配对。"""
    main_suite = get_benchmark_suite(
        "scheduler", "token-budget-vs-chunked-prefill-long-prompt"
    )
    assert len(main_suite.cases) == 6
    assert main_suite.interleave == (CaseDimension.BATCHING_POLICY,)
    assert [(c.key.batching_policy, c.key.token_budget) for c in main_suite.cases] == [
        ("token-budget", 256),
        ("chunked-prefill", 256),
        ("token-budget", 512),
        ("chunked-prefill", 512),
        ("token-budget", 1024),
        ("chunked-prefill", 1024),
    ]
    prof = main_suite.cases[0].workload_profile
    assert prof.prompt_source == SyntheticPrompts(prompt_lens=(128, 128, 2048))
    assert prof.output_budgets == (48, 48, 8)
    assert prof.arrival_ms == (0.0, 0.0, 200.0)
    assert main_suite.comparison is not None
    assert main_suite.comparison.group_by == (
        CaseDimension.WORKLOAD_ID,
        CaseDimension.TOKEN_BUDGET,
    )
    assert main_suite.comparison.baseline == {
        CaseDimension.BATCHING_POLICY: "token-budget"
    }

    short_ctrl = get_benchmark_suite(
        "scheduler", "token-budget-vs-chunked-prefill-short-control"
    )
    assert len(short_ctrl.cases) == 2
    assert [(c.key.batching_policy, c.key.token_budget) for c in short_ctrl.cases] == [
        ("token-budget", 256),
        ("chunked-prefill", 256),
    ]
    assert short_ctrl.cases[0].workload_profile.prompt_source.prompt_lens == (
        128,
        128,
        128,
    )

    no_dec_ctrl = get_benchmark_suite(
        "scheduler", "token-budget-vs-chunked-prefill-no-decode-control"
    )
    assert len(no_dec_ctrl.cases) == 6
    assert no_dec_ctrl.cases[0].workload_profile.prompt_source.prompt_lens == (2048,)
    assert no_dec_ctrl.cases[0].workload_profile.arrival_ms == (0.0,)


def test_chunked_prefill_suite_end_to_end_cpu(tmp_path, tiny_model_config):
    """CPU 端到端运行 token-budget vs chunked-prefill 迷你套件，验证指标对比与记录落盘校
    验。"""
    from types import SimpleNamespace

    import torch

    from mini_infra.bench.efficiency import HardwarePeakSpecs
    from mini_infra.bench.result import (
        build_benchmark_record,
        validate_benchmark_record,
    )
    from mini_infra.bench.scheduler.run_suite import run_suite
    from mini_infra.bench.spec import load_suite_spec
    from mini_infra.bench.suite import BenchmarkSuite

    spec_path = tmp_path / "mini-chunked.yaml"
    spec_path.write_text(
        """name: mini-chunked
execution: {warmup: 0, repeats: 2, interleave: [batching_policy]}
system:
  engine_mode: scheduler
  batching_method: continuous-batching
  caching_spec: {kind: paged-kv-cache, block_size: 4}
  scheduler_spec: {max_running_requests: 3}
sweep:
  system:
    scheduler_spec:
      - {batching_policy: {kind: token-budget, token_budget: 4}}
      - {batching_policy: {kind: chunked-prefill, token_budget: 4}}
workload:
  id: mini_interference
  groups:
    - {count: 2, prompt_len: 4, output_len: 4, arrival_ms: 0}
    - {count: 1, prompt_len: 12, output_len: 2, arrival_ms: 0}
comparison:
  group_by: [workload_id, token_budget]
  baseline: {batching_policy: token-budget}
  metrics:
    - {path: schedule_metrics.itl_ms_max, kind: reduction, name: ITL-max}
    - {path: schedule_metrics.ttft_ms_p95, kind: speedup, name: TTFT-p95}
    - {path: schedule_metrics.max_prefill_step_ms, kind: reduction, name: max-prefill-ms}
""",
        encoding="utf-8",
    )
    suite = BenchmarkSuite.from_spec(load_suite_spec(spec_path))
    results = run_suite(
        tiny_model_config,
        torch.device("cpu"),
        suite,
    )
    assert len(results) == 2
    tb_res, cp_res = results
    assert tb_res.schedule_metrics.num_oversize_prefill_steps.median == 1.0
    assert cp_res.schedule_metrics.num_oversize_prefill_steps.median == 0.0
    assert cp_res.schedule_metrics.max_prefill_step_tokens.median <= 4.0

    assert suite.comparison is not None
    comps = compute_comparisons(results, suite.comparison)
    assert [c.metric_name for c in comps] == [
        "ITL-max",
        "TTFT-p95",
        "max-prefill-ms",
    ]

    record = build_benchmark_record(
        SimpleNamespace(tag="dev"),
        tiny_model_config,
        "|".join(str(m) for m in suite.engine_configs()),
        results,
        {},
        {"gpu": "CPU"},
        HardwarePeakSpecs(None, None),
        None,
        {"commit": "deadbeef", "dirty": False},
        suite.warmup,
        suite.repeats,
        suite_info=suite.to_dict(),
        engine="scheduler",
        comparisons=comps,
    )
    validated = validate_benchmark_record(record.to_dict())
    assert len(validated.cases) == 2 and len(validated.comparisons) == 3


def test_prefix_caching_builtin_suite():
    """验证共享长前缀 prefix caching 主实验套件的展开、用例身份键与对比配对。"""
    suite = get_benchmark_suite(
        "scheduler", "prefix-caching-disabled-vs-enabled-shared-prefix"
    )
    assert suite.interleave == (CaseDimension.PREFIX_CACHING,)
    assert (suite.warmup, suite.repeats) == (1, 3)
    assert [c.key.prefix_caching for c in suite.cases] == [False, True]
    disabled, enabled = (c.key for c in suite.cases)
    assert (enabled.max_running_requests, enabled.block_size) == (1, 16)
    assert (enabled.batching_policy, enabled.token_budget) == ("chunked-prefill", 512)
    assert "prefix_caching" not in disabled.canonical_id
    assert enabled.canonical_id.endswith(
        "/prefix_caching=enabled/sched=chunked-prefill/budget=512"
    )
    assert enabled.to_dict()["prefix_caching"] is True
    assert "prefix_caching" not in disabled.to_dict()
    assert enabled.abbreviated_engine_config == "paged+pc+cb+chunked"
    assert CaseKey.from_dict(enabled.to_dict()) == enabled
    assert enabled.engine_config.kv_cache_config.is_prefix_caching_enabled

    from mini_infra.bench.cases import SharedPrefix

    prof = suite.cases[0].workload_profile
    assert prof == suite.cases[1].workload_profile
    assert prof.workload_id == "shared_prefix_2048"
    expected_prefix = SharedPrefix("shared", 2048)
    assert prof.prompt_source == SyntheticPrompts(
        prompt_lens=(2112,) * 8, shared_prefixes=(expected_prefix,) * 8
    )
    assert prof.output_budgets == (32,) * 8
    assert prof.arrival_ms == (0.0,) * 8
    assert prof.request_groups == (
        RequestGroup("cold", 0, 1),
        RequestGroup("warm", 1, 8),
    )
    # 拆成 1 + 7 具名组与单组 count=8 生成的请求序列逐 Token 一致
    single_group = WorkloadProfile(
        "shared_prefix_2048",
        SyntheticPrompts((2112,) * 8, shared_prefixes=(expected_prefix,) * 8),
        (32,) * 8,
        (0.0,) * 8,
    )
    assert prof.to_payload(32000) == single_group.to_payload(32000)

    assert suite.comparison is not None
    assert suite.comparison.group_by == (CaseDimension.WORKLOAD_ID,)
    assert suite.comparison.baseline == {CaseDimension.PREFIX_CACHING: False}


def test_prefix_caching_suite_end_to_end_cpu(tmp_path, tiny_model_config):
    """CPU 端到端运行具名 groups（cold / warm）共享前缀迷你套件，验证 group_metrics 聚合与
    记录落盘校验。"""
    from types import SimpleNamespace

    import pydantic
    import torch

    from mini_infra.bench.efficiency import HardwarePeakSpecs
    from mini_infra.bench.result import (
        build_benchmark_record,
        validate_benchmark_record,
    )
    from mini_infra.bench.scheduler.run_suite import run_suite
    from mini_infra.bench.spec import load_suite_spec
    from mini_infra.bench.spec.common.schema import WorkloadSpec
    from mini_infra.bench.suite import BenchmarkSuite

    with pytest.raises(pydantic.ValidationError, match="重复的组名"):
        WorkloadSpec.model_validate(
            {
                "groups": [
                    {"name": "dup", "count": 1, "prompt_len": 8, "output_len": 2},
                    {"name": "dup", "count": 1, "prompt_len": 8, "output_len": 2},
                ]
            }
        )

    spec_path = tmp_path / "mini-prefix.yaml"
    spec_path.write_text(
        """name: mini-prefix
execution: {warmup: 0, repeats: 2, interleave: [prefix_caching]}
system:
  engine_mode: scheduler
  batching_method: continuous-batching
  caching_spec: {kind: paged-kv-cache, block_size: 4}
  scheduler_spec:
    max_running_requests: 1
    batching_policy: {kind: chunked-prefill, token_budget: 8}
sweep:
  system:
    caching_spec:
      - {kind: paged-kv-cache}
      - {kind: paged-kv-cache, prefix_caching: true}
workload:
  id: mini_shared
  groups:
    - {name: cold, count: 1, prompt_len: 18, shared_prefix: {id: shared, length: 16}, output_len: 3}
    - {name: warm, count: 2, prompt_len: 18, shared_prefix: {id: shared, length: 16}, output_len: 3}
comparison:
  group_by: [workload_id]
  baseline: {prefix_caching: false}
  metrics:
    - {path: group_metrics.cold.prefill_ms_p50, kind: reduction, name: cold-prefill}
    - {path: group_metrics.warm.prefill_ms_p50, kind: reduction, name: warm-prefill-p50}
    - {path: schedule_metrics.num_computed_prompt_tokens, kind: reduction, name: computed}
""",
        encoding="utf-8",
    )
    suite = BenchmarkSuite.from_spec(load_suite_spec(spec_path))
    results = run_suite(
        tiny_model_config,
        torch.device("cpu"),
        suite,
    )
    disabled_res, enabled_res = results
    # 3 × 18 Prompt Token；开启后 2 个 warm 请求各命中 16 Token（(18 - 1) // 4 = 4 个满
    # 块）
    assert disabled_res.schedule_metrics.num_computed_prompt_tokens.median == 54.0
    assert enabled_res.schedule_metrics.num_computed_prompt_tokens.median == 22.0
    assert enabled_res.group_metrics["cold"].num_computed_prompt_tokens.median == 18.0
    assert enabled_res.group_metrics["warm"].num_computed_prompt_tokens.median == 4.0
    paged = enabled_res.memory.kv_cache.paged_cache
    assert paged is not None and paged.initial_prefix_cache_hit_tokens == 2 * 32
    for res in results:
        assert res.group_metrics["cold"].request_count == 1
        assert res.group_metrics["warm"].request_count == 2
        assert res.group_metrics["cold"].prefill_ms_p50.median > 0
        assert res.group_metrics["warm"].prefill_ms_p50.median > 0
    assert "prefix_hit" in enabled_res.format_summary()
    assert "warm_pf_p50" in enabled_res.format_summary()
    assert "prefix_hit" not in disabled_res.format_summary()
    assert "warm_pf_p50" in disabled_res.format_summary()

    assert suite.comparison is not None
    comps = compute_comparisons(results, suite.comparison)
    assert [c.metric_name for c in comps] == [
        "cold-prefill",
        "warm-prefill-p50",
        "computed",
    ]

    record = build_benchmark_record(
        SimpleNamespace(tag="dev"),
        tiny_model_config,
        "|".join(str(m) for m in suite.engine_configs()),
        results,
        {},
        {"gpu": "CPU"},
        HardwarePeakSpecs(None, None),
        None,
        {"commit": "deadbeef", "dirty": False},
        suite.warmup,
        suite.repeats,
        suite_info=suite.to_dict(),
        engine="scheduler",
        comparisons=comps,
    )
    validated = validate_benchmark_record(record.to_dict())
    disabled_rec, enabled_rec = validated.cases
    assert disabled_rec.paged_cache_config is not None
    assert not disabled_rec.paged_cache_config.prefix_caching
    assert enabled_rec.paged_cache_config is not None
    assert enabled_rec.paged_cache_config.prefix_caching
    assert enabled_rec.group_metrics is not None
    assert enabled_rec.group_metrics["warm"].request_count == 2
    assert validated.comparisons[0].candidate_key.prefix_caching


def test_flash_attention_builtin_suite():
    """验证 eager vs flash Chunked Prefill 端到端套件展开、用例身份键、奇偶交替排期与对比
    指标。"""
    from mini_infra.bench.scheduler.plan import RunPhase, build_scheduler_run_plan

    suite = get_benchmark_suite("scheduler", "eager-vs-flash-chunked-prefill")
    assert suite.interleave == (CaseDimension.ATTENTION_BACKEND,)
    assert (suite.warmup, suite.repeats) == (1, 3)
    assert [c.key.attention_backend for c in suite.cases] == ["eager", "flash"]
    eager_key, flash_key = (c.key for c in suite.cases)
    assert (flash_key.max_running_requests, flash_key.block_size) == (1, 16)
    assert (flash_key.batching_policy, flash_key.token_budget) == (
        "chunked-prefill",
        256,
    )
    assert "attn=" not in eager_key.canonical_id
    assert flash_key.canonical_id.endswith(
        "/block=16/sched=chunked-prefill/budget=256/attn=flash"
    )
    assert "attention_backend" not in eager_key.to_dict()
    assert flash_key.to_dict()["attention_backend"] == "flash"
    assert eager_key.abbreviated_engine_config == "paged+cb+chunked"
    assert flash_key.abbreviated_engine_config == "paged+cb+chunked+flash"
    assert CaseKey.from_dict(flash_key.to_dict()) == flash_key
    assert flash_key.engine_config.attention_backend == "flash"

    prof = suite.cases[0].workload_profile
    assert prof == suite.cases[1].workload_profile
    assert prof.workload_id == "chunked_prefill_2048"
    assert prof.prompt_source.prompt_lens == (2048,)
    assert prof.output_budgets == (16,)
    assert prof.arrival_ms == (0.0,)

    plan = build_scheduler_run_plan(
        suite.cases,
        warmup=suite.warmup,
        repeats=suite.repeats,
        interleave=suite.interleave,
    )
    assert [(p.phase, p.repeat_idx, p.case.key.attention_backend) for p in plan] == [
        (RunPhase.WARMUP, None, "eager"),
        (RunPhase.WARMUP, None, "flash"),
        (RunPhase.MEASURE, 0, "eager"),
        (RunPhase.MEASURE, 0, "flash"),
        (RunPhase.MEASURE, 1, "flash"),
        (RunPhase.MEASURE, 1, "eager"),
        (RunPhase.MEASURE, 2, "eager"),
        (RunPhase.MEASURE, 2, "flash"),
    ]

    assert suite.comparison is not None
    assert suite.comparison.group_by == (CaseDimension.WORKLOAD_ID,)
    assert suite.comparison.baseline == {CaseDimension.ATTENTION_BACKEND: "eager"}
    assert [m._display_name for m in suite.comparison.metrics] == [
        "model-time",
        "makespan",
        "service-ttft",
        "throughput",
        "peak-mem",
    ]


def test_varlen_attention_builtin_suites():
    """验证两个 Varlen Attention 对比套件共用基底负载、正确展开与交替排期。"""
    from mini_infra.bench.scheduler.plan import build_scheduler_run_plan

    vs_eager = get_benchmark_suite("scheduler", "paged-eager-vs-paged-flash-varlen")
    vs_dense = get_benchmark_suite("scheduler", "dense-flash-vs-paged-flash-varlen")

    assert vs_eager.interleave == (CaseDimension.ATTENTION_BACKEND,)
    assert vs_dense.interleave == (
        CaseDimension.CACHING_METHOD,
        CaseDimension.BLOCK_SIZE,
    )
    assert (vs_eager.warmup, vs_eager.repeats) == (1, 3)
    assert (vs_dense.warmup, vs_dense.repeats) == (1, 3)

    expected_wids = [
        "varlen_prefill_skew",
        "long_context_decode",
        "mixed_continuous_serving",
    ]
    assert [
        (c.key.workload_id, c.key.caching_method, c.key.attention_backend)
        for c in vs_eager.cases
    ] == [
        (wid, "paged-kv-cache", backend)
        for wid in expected_wids
        for backend in ("eager", "flash")
    ]
    assert [
        (c.key.workload_id, c.key.caching_method, c.key.attention_backend)
        for c in vs_dense.cases
    ] == [
        (wid, cache, "flash")
        for wid in expected_wids
        for cache in ("dense-kv-cache", "paged-kv-cache")
    ]

    # 两套件共用完全一致的三类负载画像
    assert [c.workload_profile for c in vs_eager.cases[::2]] == [
        c.workload_profile for c in vs_dense.cases[::2]
    ]
    skew, decode, mixed = (c.workload_profile for c in vs_eager.cases[::2])
    assert skew.prompt_source.prompt_lens == (2048, *([64] * 7))
    assert decode.prompt_source.prompt_lens == (2048, 2048, 128, 128)
    assert decode.output_budgets == (64,) * 4
    assert mixed.num_total_requests == 16
    assert mixed.arrival_ms == (*([0.0] * 6), *([150.0] * 10))

    assert vs_eager.comparison is not None
    assert vs_eager.comparison.baseline == {CaseDimension.ATTENTION_BACKEND: "eager"}
    assert vs_dense.comparison is not None
    assert vs_dense.comparison.baseline == {
        CaseDimension.CACHING_METHOD: "dense-kv-cache"
    }

    for suite in (vs_eager, vs_dense):
        plan = build_scheduler_run_plan(
            suite.cases,
            warmup=suite.warmup,
            repeats=suite.repeats,
            interleave=suite.interleave,
        )
        assert len(plan) == 3 * (2 + 6)


def test_ragged_batch_builtin_suite():
    """验证 chunked-prefill-vs-ragged-batch 套件展开、单变量对照配置与交替排期。"""
    from mini_infra.bench.scheduler.plan import build_scheduler_run_plan

    suite = get_benchmark_suite("scheduler", "chunked-prefill-vs-ragged-batch")
    assert suite.interleave == (CaseDimension.BATCHING_POLICY,)
    assert (suite.warmup, suite.repeats) == (1, 3)

    expected_wids = ["pd_co_scheduling", "mixed_length_burst"]
    assert [
        (
            c.key.workload_id,
            c.key.caching_method,
            c.key.attention_backend,
            c.key.batching_policy,
            c.key.token_budget,
        )
        for c in suite.cases
    ] == [
        (wid, "paged-kv-cache", "flash", policy, 256)
        for wid in expected_wids
        for policy in ("chunked-prefill", "ragged-batch")
    ]

    pd_profile, burst_profile = (
        suite.cases[0].workload_profile,
        suite.cases[2].workload_profile,
    )
    assert pd_profile.prompt_source.prompt_lens == (*([256] * 4), *([2048] * 4))
    assert pd_profile.arrival_ms == (*([0.0] * 4), 100.0, 100.0, 220.0, 220.0)
    assert burst_profile.prompt_source.prompt_lens == (
        *([64] * 5),
        2048,
        *([64] * 5),
        1536,
    )
    assert burst_profile.arrival_ms == (*([0.0] * 6), *([150.0] * 6))

    assert suite.comparison is not None
    assert suite.comparison.baseline == {CaseDimension.BATCHING_POLICY: "chunked-prefill"}
    assert [m.name for m in suite.comparison.metrics] == [
        "model-time",
        "makespan",
        "ITL-p95",
        "ITL-max",
        "TTFT-p95",
        "throughput",
    ]
    plan = build_scheduler_run_plan(
        suite.cases,
        warmup=suite.warmup,
        repeats=suite.repeats,
        interleave=suite.interleave,
    )
    assert len(plan) == 2 * (2 + 6)


def test_cuda_graph_decode_scaling_builtin_suite():
    """验证 eager-vs-cuda-graph-decode-scaling 套件展开、CaseKey 序列化、奇偶交替排期与对
    比指标。"""
    from mini_infra.bench.scheduler.plan import RunPhase, build_scheduler_run_plan

    suite = get_benchmark_suite("scheduler", "eager-vs-cuda-graph-decode-scaling")
    assert suite.interleave == (CaseDimension.CUDAGRAPH_MODE,)
    assert (suite.warmup, suite.repeats) == (1, 3)

    expected_wids = [f"b{c}_p{p}_o33" for c in (1, 2, 4, 8) for p in (128, 512, 2048)]
    assert [
        (
            c.key.workload_id,
            c.key.caching_method,
            c.key.attention_backend,
            c.key.cudagraph_mode,
        )
        for c in suite.cases
    ] == [
        (wid, "paged-kv-cache", "flash", cg_mode)
        for wid in expected_wids
        for cg_mode in ("none", "full-decode")
    ]

    eager_key, cg_key = suite.cases[0].key, suite.cases[1].key
    assert (cg_key.max_running_requests, cg_key.block_size) == (8, 16)
    assert "cudagraph_mode=" not in eager_key.canonical_id
    assert cg_key.canonical_id.endswith("/block=16/attn=flash/cudagraph_mode=full-decode")
    assert "cudagraph_mode" not in eager_key.to_dict()
    assert cg_key.to_dict()["cudagraph_mode"] == "full-decode"
    assert eager_key.abbreviated_engine_config == "paged+cb+flash"
    assert cg_key.abbreviated_engine_config == "paged+cb+flash+cg(full)"
    assert CaseKey.from_dict(cg_key.to_dict()) == cg_key
    assert eager_key.engine_config.cudagraph_mode == "none"
    assert cg_key.engine_config.cudagraph_mode == "full-decode"

    assert suite.comparison is not None
    assert suite.comparison.group_by == (CaseDimension.WORKLOAD_ID,)
    assert suite.comparison.baseline == {CaseDimension.CUDAGRAPH_MODE: "none"}
    assert [m.name for m in suite.comparison.metrics] == [
        "decode-step",
        "decode-host-submit",
        "ITL-p50",
        "prefill-p50",
        "makespan",
        "throughput",
        "peak-mem",
    ]

    plan = build_scheduler_run_plan(
        suite.cases[:2],
        warmup=suite.warmup,
        repeats=suite.repeats,
        interleave=suite.interleave,
    )
    assert [(p.phase, p.repeat_idx, p.case.key.cudagraph_mode) for p in plan] == [
        (RunPhase.WARMUP, None, "none"),
        (RunPhase.WARMUP, None, "full-decode"),
        (RunPhase.MEASURE, 0, "none"),
        (RunPhase.MEASURE, 0, "full-decode"),
        (RunPhase.MEASURE, 1, "full-decode"),
        (RunPhase.MEASURE, 1, "none"),
        (RunPhase.MEASURE, 2, "none"),
        (RunPhase.MEASURE, 2, "full-decode"),
    ]


def test_cuda_graph_serving_builtin_suite():
    """验证 eager-vs-cuda-graph-serving 套件展开（prefill-first × ragged-batch ×
    cudagraph_mode）与分组对比。"""
    from mini_infra.bench.scheduler.plan import build_scheduler_run_plan

    suite = get_benchmark_suite("scheduler", "eager-vs-cuda-graph-serving")
    assert suite.interleave == (CaseDimension.CUDAGRAPH_MODE,)
    assert (suite.warmup, suite.repeats) == (1, 3)

    expected_wids = ["dynamic_padded_decode", "long_prefill_dilution"]
    assert [
        (
            c.key.workload_id,
            c.key.batching_policy,
            c.key.token_budget,
            c.key.cudagraph_mode,
        )
        for c in suite.cases
    ] == [
        (wid, policy, budget, cg_mode)
        for wid in expected_wids
        for policy, budget in (("prefill-first", None), ("ragged-batch", 256))
        for cg_mode in ("none", "full-decode", "piecewise", "full-and-piecewise")
    ]

    assert suite.comparison is not None
    assert suite.comparison.group_by == (
        CaseDimension.WORKLOAD_ID,
        CaseDimension.BATCHING_POLICY,
    )
    assert suite.comparison.baseline == {CaseDimension.CUDAGRAPH_MODE: "none"}
    plan = build_scheduler_run_plan(
        suite.cases,
        warmup=suite.warmup,
        repeats=suite.repeats,
        interleave=suite.interleave,
    )
    assert len(plan) == 4 * (4 + 12)
