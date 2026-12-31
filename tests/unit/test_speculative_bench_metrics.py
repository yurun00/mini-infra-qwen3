"""Stage 2 单元测试：Speculative 指标、CaseKey、Record Schema 与报告诊断（纯 CPU）。"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from mini_infra.bench.cases import (
    BenchmarkCase,
    CaseKey,
    SyntheticPrompts,
    WorkloadProfile,
)
from mini_infra.bench.efficiency import HardwarePeakSpecs, ModelCostProfile
from mini_infra.bench.plotting.report import generate_profiling_summary
from mini_infra.bench.plotting.tidy import records_to_wide_df
from mini_infra.bench.result import (
    SchedulerBenchmarkRecord,
    build_benchmark_record,
    validate_benchmark_record,
)
from mini_infra.bench.scheduler.format import format_table
from mini_infra.bench.scheduler.results import SchedulerCaseResult
from mini_infra.bench.stats import DistributionStats
from mini_infra.config import (
    BatchingMethod,
    EngineConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    SpeculativeConfig,
)
from mini_infra.core import (
    RequestMetrics,
    SequenceOutput,
    make_requests,
)
from mini_infra.engine import run_scheduler
from mini_infra.engine.metrics import (
    ScheduleEvent,
    SpeculativeMetrics,
    compute_request_aggregated_metrics,
    summarize_schedule,
)
from mini_infra.worker import open_resource_pool


def test_decode_tpot_ms_metric_and_aggregation():
    rm_single = RequestMetrics(
        request_idx=0,
        arrival_ms=0.0,
        admitted_ms=0.0,
        first_token_ms=10.0,
        completion_ms=10.0,
        num_output_tokens=1,
        token_times_ms=(10.0,),
    )
    assert rm_single.decode_tpot_ms == 0.0

    rm_multi = RequestMetrics(
        request_idx=1,
        arrival_ms=0.0,
        admitted_ms=1.0,
        first_token_ms=11.0,
        completion_ms=31.0,
        num_output_tokens=5,
        token_times_ms=(11.0, 11.0, 11.0, 21.0, 31.0),
    )
    # (31 - 11) / (5 - 1) = 5.0 ms/token，不因同验证步零间隔而坍缩
    assert rm_multi.decode_tpot_ms == pytest.approx(5.0)

    seqs = [
        SequenceOutput(0, [1], prompt_len=4, output_len=1, finish_reason="max_tokens"),
        SequenceOutput(
            1, [1, 2, 3, 4, 5], prompt_len=4, output_len=5, finish_reason="max_tokens"
        ),
    ]
    agg = compute_request_aggregated_metrics([rm_single, rm_multi], seqs)
    # 业界标准：单 Token 请求无 Decode 阶段，聚合 TPOT 时自动跳过，不被 0.0 拉低 P50
    assert agg.decode_tpot_ms_p50 == pytest.approx(5.0)
    assert agg.decode_tpot_ms_p95 == pytest.approx(5.0)
    assert agg.to_dict()["decode_tpot_ms_p50"] == pytest.approx(5.0)
    assert agg.to_dict()["decode_tpot_ms_p95"] == pytest.approx(5.0)

    # 全为单 Token 请求时安全回退为 0.0
    agg_single_only = compute_request_aggregated_metrics([rm_single], [seqs[0]])
    assert agg_single_only.decode_tpot_ms_p50 == pytest.approx(0.0)
    assert agg_single_only.decode_tpot_ms_p95 == pytest.approx(0.0)


def test_case_key_and_benchmark_case_for_speculative():
    base_key = CaseKey(
        workload_id="demo_workload",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=1,
        block_size=16,
        batching_policy="ragged-batch",
        token_budget=256,
        attention_backend="flash",
    )
    assert "spec_k" not in base_key.canonical_id
    assert "num_speculative_tokens" not in base_key.to_dict()
    assert base_key.engine_config.speculative_config is None
    assert CaseKey.from_dict(base_key.to_dict()) == base_key

    spec_key = CaseKey(
        workload_id="demo_workload",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=1,
        block_size=16,
        batching_policy="ragged-batch",
        token_budget=256,
        attention_backend="flash",
        num_speculative_tokens=4,
        draft_model="Qwen/Qwen3-0.6B",
    )
    assert spec_key.canonical_id.endswith("/draft=Qwen_Qwen3-0.6B/spec_k=4")
    assert spec_key.abbreviated_engine_config.endswith("+spec")
    assert "| spec_k=4" in spec_key.abbreviated_display_name
    assert spec_key.engine_config.speculative_config == SpeculativeConfig(
        4, model="Qwen/Qwen3-0.6B"
    )
    assert CaseKey.from_dict(spec_key.to_dict()) == spec_key

    case = BenchmarkCase(
        workload_profile=WorkloadProfile(
            "demo_workload", SyntheticPrompts((8,)), (6,), (0.0,)
        ),
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=16),
        scheduler_config=SchedulerConfig(
            max_running_requests=1,
            batching_policy=RaggedBatchConfig(256),
        ),
        attention_backend="flash",
        speculative_config=SpeculativeConfig(4, model="Qwen/Qwen3-0.6B"),
    )
    assert case.key == spec_key
    assert case.engine_config == spec_key.engine_config

    # 携带 draft_model / draft_revision 描述符时 CaseKey 与 CaseKeyRecord 完整往返
    from mini_infra.bench.result import CaseKeyRecord

    draft_key = CaseKey(
        workload_id="demo_workload",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=1,
        block_size=16,
        batching_policy="ragged-batch",
        token_budget=256,
        attention_backend="flash",
        num_speculative_tokens=4,
        draft_model="Qwen/Qwen3-0.6B",
        draft_revision="rev-draft",
    )
    assert "/draft=Qwen_Qwen3-0.6B/draft_rev=rev-draft/spec_k=4" in draft_key.canonical_id
    assert "draft=Qwen3-0.6B" in draft_key.abbreviated_display_name
    assert draft_key.engine_config.speculative_config == SpeculativeConfig(
        4, model="Qwen/Qwen3-0.6B", revision="rev-draft"
    )
    assert CaseKey.from_dict(draft_key.to_dict()) == draft_key
    rec = CaseKeyRecord.model_validate(draft_key.to_dict())
    assert rec.draft_model == "Qwen/Qwen3-0.6B"
    assert rec.draft_revision == "rev-draft"

    draft_case = BenchmarkCase(
        workload_profile=WorkloadProfile(
            "demo_workload", SyntheticPrompts((8,)), (6,), (0.0,)
        ),
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=16),
        scheduler_config=SchedulerConfig(
            max_running_requests=1,
            batching_policy=RaggedBatchConfig(256),
        ),
        attention_backend="flash",
        speculative_config=SpeculativeConfig(
            4, model="Qwen/Qwen3-0.6B", revision="rev-draft"
        ),
    )
    assert draft_case.key == draft_key

    with pytest.raises(ValueError, match="必须同时指定 num_speculative_tokens"):
        CaseKey(workload_id="w", draft_model="Qwen/Qwen3-0.6B")
    with pytest.raises(ValueError, match="必须同时提供 draft_model"):
        CaseKey(workload_id="w", num_speculative_tokens=4, draft_revision="rev")
    unbound_key = CaseKey(
        workload_id="w",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=1,
        block_size=16,
        batching_policy="ragged-batch",
        token_budget=256,
        num_speculative_tokens=4,
    )
    assert unbound_key.draft_model is None
    assert unbound_key.engine_config.speculative_config == SpeculativeConfig(4)


def test_speculative_metrics_end_to_end_results_schema_and_report(
    diverse_model_config, small_draft_model_config
):
    reqs = make_requests([[1, 3, 5, 7, 9, 11]], [8])
    workload = WorkloadProfile.from_requests("spec_e2e", reqs)

    base_cfg = EngineConfig(
        PagedCacheConfig(block_size=4),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=1,
            batching_policy=RaggedBatchConfig(32),
        ),
    )
    spec_cfg = replace(
        base_cfg,
        speculative_config=SpeculativeConfig(2, model=small_draft_model_config.model),
    )

    with open_resource_pool():
        base_runs = [
            run_scheduler(
                base_cfg,
                diverse_model_config,
                "cpu",
                reqs,
                eos_token_id=-1,
                stop_on_eos=False,
            )
            for _ in range(2)
        ]
        spec_runs = [
            run_scheduler(
                spec_cfg,
                diverse_model_config,
                "cpu",
                reqs,
                eos_token_id=-1,
                stop_on_eos=False,
            )
            for _ in range(2)
        ]

    # 验证单次 SpeculativeMetrics.to_dict（含/不含事件明细）与 slot_utilization 不破百
    assert spec_runs[0].batch_info is not None
    assert spec_runs[0].batch_info.slot_utilization == pytest.approx(1.0)
    assert all(
        e.num_scheduled_requests == e.physical_batch_size for e in spec_runs[0].events
    )
    sm0 = spec_runs[0].speculative_metrics
    assert sm0 is not None
    expected_all_acc = (
        sum(1 for ev in sm0.request_verify_events if ev.is_all_accepted)
        / len(sm0.request_verify_events)
        if sm0.request_verify_events
        else 0.0
    )
    assert sm0.all_accepted_rate == pytest.approx(expected_all_acc)
    d_no_ev = sm0.to_dict()
    assert "request_verify_events" not in d_no_ev
    assert d_no_ev["num_speculative_tokens"] == 2
    assert d_no_ev["all_accepted_rate"] == pytest.approx(expected_all_acc)
    d_with_ev = sm0.to_dict(should_include_events=True)
    assert len(d_with_ev["request_verify_events"]) == sm0.num_request_verify_events
    json.dumps(d_with_ev)

    base_case = BenchmarkCase(
        workload_profile=workload,
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=4),
        scheduler_config=base_cfg.scheduler_config,
    )
    spec_case = BenchmarkCase(
        workload_profile=workload,
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=4),
        scheduler_config=base_cfg.scheduler_config,
        speculative_config=SpeculativeConfig(2, model=small_draft_model_config.model),
    )

    fake_cost = ModelCostProfile(
        n_params=1_000_000,
        weight_bytes=2_000_000,
        kv_bytes_per_token=1024,
        attn_flop_coeff=512,
    )
    fake_peaks = HardwarePeakSpecs(bandwidth_gbs=300.0, tflops=121.0)
    base_res = SchedulerCaseResult.from_runs(
        base_case.key, workload, base_runs, cost=fake_cost, peaks=fake_peaks
    )
    spec_res = SchedulerCaseResult.from_runs(
        spec_case.key, workload, spec_runs, cost=fake_cost, peaks=fake_peaks
    )

    assert base_res.efficiency is not None
    assert base_res.efficiency.prefill_mfu is not None
    assert base_res.efficiency.prefill_mfu > 0.0
    assert base_res.efficiency.decode_mbu is not None
    assert base_res.efficiency.decode_mbu > 0.0
    assert spec_res.efficiency is not None
    assert spec_res.efficiency.prefill_mfu is not None
    assert spec_res.memory.kv_cache.paged_cache is not None
    assert 0.0 < spec_res.memory.kv_cache.paged_cache.mean_block_utilization <= 1.0
    assert spec_res.metrics.total_throughput_tok_s.median > (
        spec_res.metrics.throughput_tok_s.median
    )
    assert spec_res.schedule_metrics.ttft_ms_p99.median >= (
        spec_res.schedule_metrics.ttft_ms_p95.median
    )
    assert spec_res.schedule_metrics.num_eager_steps.median == len(spec_res.sample_events)
    assert spec_res.schedule_metrics.mean_prefill_step_tokens.median > 0.0
    assert spec_res.schedule_metrics.cudagraph_padding_efficiency is None
    assert spec_res.schedule_metrics.num_split_kv_decode_steps.median == 0.0
    assert spec_res.schedule_metrics.mean_decode_num_splits is None
    assert any(ev.draft_model_ms > 0.0 for ev in spec_res.sample_events)

    assert base_res.speculative_metrics is None
    assert spec_res.packing is not None
    assert spec_res.packing.slot_utilization.mean == pytest.approx(1.0)
    assert "tpot_p50" not in base_res.format_summary()
    assert isinstance(spec_res.speculative_metrics, SpeculativeMetrics)
    assert isinstance(spec_res.speculative_metrics.draft_model_ms, DistributionStats)
    assert isinstance(
        spec_res.speculative_metrics.num_request_verify_events, DistributionStats
    )
    assert isinstance(
        spec_res.speculative_metrics.num_draft_forward_steps, DistributionStats
    )
    assert isinstance(spec_res.speculative_metrics.acceptance_rate, DistributionStats)
    assert isinstance(spec_res.speculative_metrics.all_accepted_rate, DistributionStats)
    assert spec_res.speculative_metrics.all_accepted_rate.median == pytest.approx(
        expected_all_acc
    )
    assert isinstance(
        spec_res.speculative_metrics.mean_accepted_tokens_per_round, DistributionStats
    )
    assert isinstance(
        spec_res.speculative_metrics.mean_acceptance_length, DistributionStats
    )
    assert spec_res.speculative_metrics.num_speculative_tokens == 2
    assert spec_res.speculative_metrics.num_request_verify_events.mean >= 1
    assert len(spec_res.speculative_metrics.acceptance_rate_per_pos) == 2
    assert all(
        isinstance(v, DistributionStats)
        for v in (
            *spec_res.speculative_metrics.num_accepted_tokens_per_pos,
            *spec_res.speculative_metrics.num_proposed_tokens_per_pos,
            *spec_res.speculative_metrics.acceptance_rate_per_pos,
        )
    )
    assert spec_res.speculative_metrics.draft_kv_cache_pool_bytes > 0
    assert "tpot_p50" in spec_res.format_summary()
    assert "acc" in spec_res.format_summary()
    assert all("decode_tpot_ms_p50" in s for s in spec_res.repeat_samples)

    # 非 speculative 表格不追加新列；含 speculative 时统一追加 6 列（含 draft_model）
    base_table = format_table([base_res], suite_name="demo")
    assert "spec_k" not in base_table
    mixed_table = format_table([base_res, spec_res], suite_name="demo")
    mixed_headers = [c.strip() for c in mixed_table.splitlines()[0].split("|")]
    assert "draft_model" in mixed_headers
    assert "spec_k" in mixed_headers
    assert "decode_tpot_ms_p50_mean" in mixed_headers
    assert "acceptance_rate" in mixed_headers
    assert "draft_model_ms_mean" in mixed_headers

    # 含 draft_model 描述符时展示短名
    spec_with_model_case = BenchmarkCase(
        workload_profile=workload,
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=4),
        scheduler_config=base_cfg.scheduler_config,
        speculative_config=SpeculativeConfig(2, model="Qwen/Qwen3-0.6B"),
    )
    spec_with_model_res = SchedulerCaseResult.from_runs(
        spec_with_model_case.key, workload, spec_runs
    )
    model_table = format_table([base_res, spec_with_model_res], suite_name="demo")
    assert "Qwen3-0.6B" in model_table

    # 混合 None / 非 None speculative_metrics 报错
    with pytest.raises(ValueError, match="必须全部存在或全部为 None"):
        SchedulerCaseResult.from_runs(
            spec_case.key, workload, [base_runs[0], spec_runs[0]]
        )

    # Pydantic Schema 校验 + tidy + report 全链路
    single_record = build_benchmark_record(
        SimpleNamespace(tag="v_spec", release_feature="speculative decoding"),
        diverse_model_config,
        str(spec_cfg),
        [spec_res],
        {},
        {"gpu": "CPU"},
        HardwarePeakSpecs(None, None),
        None,
        {"commit": "deadbeef", "dirty": False},
        warmup=0,
        repeats=2,
        engine="scheduler",
    )
    validated = validate_benchmark_record(single_record.to_dict())
    assert isinstance(validated, SchedulerBenchmarkRecord)
    assert validated.model is not None
    assert validated.model.model == diverse_model_config.model
    assert validated.model.vocab_size == diverse_model_config.vocab_size
    assert validated.cases[0].speculative_metrics is not None
    assert validated.cases[0].speculative_metrics.num_speculative_tokens == 2
    assert validated.cases[0].schedule.decode_tpot_ms_p50 is not None
    assert validated.cases[0].schedule.decode_tpot_ms_p95 is not None
    assert validated.cases[0].schedule.decode_tpot_ms_p99 is not None
    assert validated.cases[0].schedule.num_eager_steps is not None
    assert validated.cases[0].total_throughput_tok_s is not None
    assert validated.cases[0].efficiency is not None
    assert validated.cases[0].memory.kv_cache.paged_cache is not None
    assert (
        validated.cases[0].memory.kv_cache.paged_cache.mean_block_utilization is not None
    )
    assert all(
        ev.get("cudagraph_mode") == "none" for ev in validated.cases[0].sample_event_trace
    )
    assert any(
        float(ev.get("draft_model_ms", 0.0)) > 0.0
        for ev in validated.cases[0].sample_event_trace
    )

    wide_df = records_to_wide_df([validated])
    assert "decode_tpot_ms_p50.median" in wide_df.columns
    assert "decode_tpot_ms_p95.median" in wide_df.columns
    assert wide_df["model"].iloc[0] == diverse_model_config.model

    summary = generate_profiling_summary(validated)
    assert "Speculative Decoding（k=2）" in summary
    assert "草稿接受率" in summary
    assert "Draft 前向耗时" in summary
    assert "下一步核心演进方向" not in summary


def test_slot_utilization_uses_scheduled_requests_not_output_tokens():
    """Speculative 多 Token 验证步按调度请求行数计 slot_utilization，不因产出数破百。"""
    from mini_infra.core import Request, RequestState, RequestStatus, SchedulePhase

    # 1 条请求在 2 步内产出 6 个 Token（模拟 Prefill + Speculative 一次接受 5 Token），
    # 但总执行物理行数只有 2，slot_utilization 必须恒为 1.0 而非 3.0。
    state = RequestState(
        request=Request(request_idx=0, token_ids=(1, 2, 3, 4), max_new_tokens=6),
        status=RequestStatus.FINISHED,
        admitted_ms=0.0,
        first_token_ms=5.0,
        completion_ms=10.0,
        token_times_ms=[5.0, 10.0, 10.0, 10.0, 10.0, 10.0],
        finish_reason="max_tokens",
    )
    state.all_token_ids.extend([10, 11, 12, 13, 14, 15])
    events = [
        ScheduleEvent(
            phase=SchedulePhase.PREFILL,
            admitted_request_ids=(0,),
            finished_request_ids=(),
            physical_batch_size=1,
            num_scheduled_requests=1,
            num_active_requests=1,
            num_generated_tokens=1,
            num_scheduled_tokens=4,
            step_ms=5.0,
            model_ms=4.5,
            cache_management_ms=0.5,
            scheduler_ms=0.1,
            live_kv_cache_bytes=0,
        ),
        ScheduleEvent(
            phase=SchedulePhase.DECODE,
            admitted_request_ids=(),
            finished_request_ids=(0,),
            physical_batch_size=1,
            num_scheduled_requests=1,
            num_active_requests=1,
            num_generated_tokens=5,
            num_scheduled_tokens=5,
            step_ms=5.0,
            model_ms=4.5,
            cache_management_ms=0.5,
            scheduler_ms=0.1,
            live_kv_cache_bytes=0,
        ),
    ]
    summary = summarize_schedule(BatchingMethod.CONTINUOUS, [state], events, 2, 0.0, 0.0)
    assert summary.batch_info is not None
    assert summary.batch_info.slot_utilization == pytest.approx(1.0)
    assert summary.batch_info.running_capacity_utilization == pytest.approx(0.5)
