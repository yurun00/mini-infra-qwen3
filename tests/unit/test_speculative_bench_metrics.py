"""Stage 2 单元测试：Speculative 指标、CaseKey、Record Schema 与报告诊断（纯 CPU）。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from mini_infra.bench.cases import BenchmarkCase, CaseKey, WorkloadProfile
from mini_infra.bench.efficiency import HardwarePeakSpecs
from mini_infra.bench.plotting.report import generate_optimization_guidance
from mini_infra.bench.plotting.tidy import records_to_wide_df
from mini_infra.bench.result import (
    SchedulerBenchmarkRecord,
    build_benchmark_record,
    validate_benchmark_record,
)
from mini_infra.bench.scheduler.format import format_table
from mini_infra.bench.scheduler.results import SchedulerCaseResult
from mini_infra.bench.stats import DistributionStats
from mini_infra.core import (
    PagedCacheConfig,
    RaggedBatchConfig,
    RequestMetrics,
    SchedulerConfig,
    SequenceOutput,
    SpeculativeConfig,
    make_requests,
)
from mini_infra.engine import BatchingMethod, EngineConfig, run_scheduler
from mini_infra.engine.metrics import (
    SpeculativeMetrics,
    compute_request_aggregated_metrics,
)
from mini_infra.model import Qwen3Config, Qwen3ForCausalLM


def _build_small_draft_model(vocab_size: int) -> Qwen3ForCausalLM:
    """构造与 Target 词表一致但更轻量的 Draft Model（CPU）。"""
    torch.manual_seed(99)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype="float32",
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    gen = torch.Generator().manual_seed(4321)
    model.lm_head.weight = torch.nn.Parameter(
        torch.randn(model.lm_head.weight.shape, generator=gen)
    )
    return model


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
    # nearest-rank 分位数：p50([0.0, 5.0]) = 0.0，p95([0.0, 5.0]) = 5.0
    assert agg.decode_tpot_ms_p50 == pytest.approx(0.0)
    assert agg.decode_tpot_ms_p95 == pytest.approx(5.0)
    assert agg.to_dict()["decode_tpot_ms_p50"] == pytest.approx(0.0)
    assert agg.to_dict()["decode_tpot_ms_p95"] == pytest.approx(5.0)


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
    )
    assert spec_key.canonical_id.endswith("/spec_k=4")
    assert spec_key.abbreviated_engine_config.endswith("+s")
    assert "| spec_k=4" in spec_key.abbreviated_display_name
    assert spec_key.engine_config.speculative_config == SpeculativeConfig(4)
    assert CaseKey.from_dict(spec_key.to_dict()) == spec_key

    case = BenchmarkCase(
        profile=WorkloadProfile("demo_workload", 1, (8,), (6,), (0.0,)),
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=16),
        scheduler_config=SchedulerConfig(
            max_running_requests=1,
            batching_policy=RaggedBatchConfig(256),
        ),
        attention_backend="flash",
        speculative_config=SpeculativeConfig(4),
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
        profile=WorkloadProfile("demo_workload", 1, (8,), (6,), (0.0,)),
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


def test_speculative_metrics_end_to_end_results_schema_and_report(diverse_model):
    draft_model = _build_small_draft_model(diverse_model.config.vocab_size)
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
    spec_cfg = base_cfg.with_speculative_config(SpeculativeConfig(2))

    base_runs = [
        run_scheduler(base_cfg, diverse_model, reqs, eos_token_id=-1, stop_on_eos=False)
        for _ in range(2)
    ]
    spec_runs = [
        run_scheduler(
            spec_cfg,
            diverse_model,
            reqs,
            eos_token_id=-1,
            stop_on_eos=False,
            draft_model=draft_model,
        )
        for _ in range(2)
    ]

    # 验证单次 SpeculativeMetrics.to_dict（含/不含事件明细）
    sm0 = spec_runs[0].speculative_metrics
    assert sm0 is not None
    d_no_ev = sm0.to_dict()
    assert "request_verify_events" not in d_no_ev
    assert d_no_ev["num_speculative_tokens"] == 2
    d_with_ev = sm0.to_dict(should_include_events=True)
    assert len(d_with_ev["request_verify_events"]) == sm0.num_request_verify_events
    json.dumps(d_with_ev)

    base_case = BenchmarkCase(
        profile=workload,
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=4),
        scheduler_config=base_cfg.scheduler_config,
    )
    spec_case = BenchmarkCase(
        profile=workload,
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=4),
        scheduler_config=base_cfg.scheduler_config,
        speculative_config=SpeculativeConfig(2),
    )

    base_res = SchedulerCaseResult.from_runs(base_case.key, base_runs, workload=workload)
    spec_res = SchedulerCaseResult.from_runs(spec_case.key, spec_runs, workload=workload)

    assert base_res.speculative_metrics is None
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
        profile=workload,
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=4),
        scheduler_config=base_cfg.scheduler_config,
        speculative_config=SpeculativeConfig(2, model="Qwen/Qwen3-0.6B"),
    )
    spec_with_model_res = SchedulerCaseResult.from_runs(
        spec_with_model_case.key, spec_runs, workload=workload
    )
    model_table = format_table([base_res, spec_with_model_res], suite_name="demo")
    assert "Qwen3-0.6B" in model_table

    # 混合 None / 非 None speculative_metrics 报错
    with pytest.raises(ValueError, match="必须全部存在或全部为 None"):
        SchedulerCaseResult.from_runs(
            spec_case.key, [base_runs[0], spec_runs[0]], workload=workload
        )

    # Pydantic Schema 校验 + tidy + report 全链路
    single_record = build_benchmark_record(
        SimpleNamespace(tag="v_spec", release_feature="speculative decoding"),
        diverse_model,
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
    assert validated.cases[0].speculative_metrics is not None
    assert validated.cases[0].speculative_metrics.num_speculative_tokens == 2
    assert validated.cases[0].schedule.decode_tpot_ms_p50 is not None
    assert validated.cases[0].schedule.decode_tpot_ms_p95 is not None

    wide_df = records_to_wide_df([validated])
    assert "decode_tpot_ms_p50.median" in wide_df.columns
    assert "decode_tpot_ms_p95.median" in wide_df.columns

    guidance = generate_optimization_guidance(validated)
    assert "Speculative Decoding（k=2）" in guidance
    assert "草稿接受率" in guidance
    assert "CUDA Graph" in guidance
