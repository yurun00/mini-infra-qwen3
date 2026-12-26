"""SLO Attainment 与 Goodput（SloSpec / SloTarget / SloMetrics）单元测试（纯 CPU）。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mini_infra.bench.cases import (
    CaseDimension,
    CaseKey,
    SyntheticPrompts,
    WorkloadProfile,
)
from mini_infra.bench.comparison import (
    Comparison,
    ComparisonMetric,
    MetricKind,
    compute_comparisons,
)
from mini_infra.bench.efficiency import HardwarePeakSpecs
from mini_infra.bench.plotting.tidy import records_to_wide_df
from mini_infra.bench.result import (
    SchedulerBenchmarkRecord,
    build_benchmark_record,
    validate_benchmark_record,
)
from mini_infra.bench.scheduler.format import format_table
from mini_infra.bench.scheduler.results import SchedulerCaseResult
from mini_infra.bench.slo import SloMetrics, SloTarget
from mini_infra.bench.spec import SloSpec
from mini_infra.config import BatchingMethod
from mini_infra.core import (
    Request,
    RequestMetrics,
    RequestState,
    RequestStatus,
    SchedulePhase,
)
from mini_infra.engine.metrics import ScheduleEvent, summarize_schedule
from mini_infra.model import ModelConfig, Qwen3Config


def _dummy_model_config() -> ModelConfig:
    arch = Qwen3Config(
        vocab_size=128,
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
    return ModelConfig("test/dummy", arch_config=arch, dtype="float32")


def _make_schedule_run(
    req_specs: list[tuple[float, float, float, int]],
    *,
    busy_ms: float = 2000.0,
):
    """构造带确定请求级延迟与 busy_ms 的 ScheduleResult。

    req_specs: [(arrival_ms, first_token_ms, completion_ms, num_output_tokens), ...]
    """
    states: list[RequestState] = []
    for req_idx, (arrival_ms, first_token_ms, completion_ms, num_out) in enumerate(
        req_specs
    ):
        req = Request(
            request_idx=req_idx,
            token_ids=tuple(range(16)),
            max_new_tokens=num_out,
            arrival_ms=arrival_ms,
        )
        if num_out == 1:
            token_times = [first_token_ms]
        else:
            step = (completion_ms - first_token_ms) / (num_out - 1)
            token_times = [first_token_ms + i * step for i in range(num_out)]
        st = RequestState(
            request=req,
            status=RequestStatus.FINISHED,
            admitted_ms=arrival_ms,
            first_token_ms=first_token_ms,
            completion_ms=completion_ms,
            token_times_ms=token_times,
            finish_reason="max_tokens",
        )
        st.all_token_ids.extend(range(100, 100 + num_out))
        states.append(st)

    events = [
        ScheduleEvent(
            phase=SchedulePhase.PREFILL,
            admitted_request_ids=tuple(range(len(states))),
            finished_request_ids=tuple(range(len(states))),
            physical_batch_size=len(states),
            num_scheduled_requests=len(states),
            num_active_requests=len(states),
            num_generated_tokens=sum(s.num_output_tokens for s in states),
            num_scheduled_tokens=16 * len(states),
            step_ms=busy_ms,
            model_ms=busy_ms,
            cache_management_ms=0.0,
            scheduler_ms=0.0,
            live_kv_cache_bytes=0,
        )
    ]
    return summarize_schedule(BatchingMethod.CONTINUOUS, states, events, 4, 0.0, 0.0)


def test_slo_target_validation_and_request_matching():
    with pytest.raises(ValueError, match="至少需要声明"):
        SloTarget()
    with pytest.raises(ValueError, match="必须大于 0"):
        SloTarget(ttft_ms=0.0)
    with pytest.raises(ValueError, match="必须大于 0"):
        SloTarget(tpot_ms=-5.0)
    with pytest.raises(ValueError, match="必须大于 0"):
        SloTarget(end_to_end_ms=0.0)

    spec = SloSpec(ttft_ms=500, tpot_ms=40.0, end_to_end_ms=3000)
    target = SloTarget.from_spec(spec)
    assert target == SloTarget(ttft_ms=500.0, tpot_ms=40.0, end_to_end_ms=3000.0)
    assert target.to_dict() == {
        "ttft_ms": 500.0,
        "tpot_ms": 40.0,
        "end_to_end_ms": 3000.0,
    }

    # 边界等值（==）判定为达标
    req_exact = RequestMetrics(
        request_idx=0,
        arrival_ms=0.0,
        admitted_ms=0.0,
        first_token_ms=500.0,
        completion_ms=900.0,
        num_output_tokens=11,  # decode_tpot = 400 / 10 = 40.0 ms
        token_times_ms=tuple(500.0 + 40.0 * i for i in range(11)),
    )
    assert target.is_request_met(req_exact) is True

    # 超出任一项即违约
    assert (
        target.is_request_met(
            RequestMetrics(
                request_idx=1,
                arrival_ms=0.0,
                admitted_ms=0.0,
                first_token_ms=500.1,
                completion_ms=900.1,
                num_output_tokens=11,
                token_times_ms=(500.1,),
            )
        )
        is False
    )
    assert (
        target.is_request_met(
            RequestMetrics(
                request_idx=2,
                arrival_ms=0.0,
                admitted_ms=0.0,
                first_token_ms=100.0,
                completion_ms=510.0,
                num_output_tokens=11,  # decode_tpot = 41.0 > 40.0
                token_times_ms=(100.0,),
            )
        )
        is False
    )
    assert (
        target.is_request_met(
            RequestMetrics(
                request_idx=3,
                arrival_ms=0.0,
                admitted_ms=0.0,
                first_token_ms=100.0,
                completion_ms=3001.0,
                num_output_tokens=101,  # decode_tpot = 29.01 <= 40, 但 E2E > 3000
                token_times_ms=(100.0,),
            )
        )
        is False
    )

    # 单输出 Token 请求无 Decode 阶段，不因 tpot_ms 违约
    req_single_tok = RequestMetrics(
        request_idx=4,
        arrival_ms=0.0,
        admitted_ms=0.0,
        first_token_ms=200.0,
        completion_ms=200.0,
        num_output_tokens=1,
        token_times_ms=(200.0,),
    )
    assert target.is_request_met(req_single_tok) is True


def test_slo_metrics_aggregation_comparison_table_and_schema_roundtrip():
    target = SloTarget(ttft_ms=500.0, tpot_ms=50.0)
    with pytest.raises(ValueError, match="runs 不能为空"):
        SloMetrics.from_runs(target, [])

    # Round 1: 4 条请求中 3 条达标（req0=10, req1=20, req2=10 tok; req3 TTFT 超标）
    # busy_ms = 2000 ms => attainment = 0.75, goodput_req_s = 1.5, goodput_tok_s = 20.0
    run1 = _make_schedule_run(
        [
            (0.0, 200.0, 560.0, 10),  # tpot = 40 -> met (10 tok)
            (0.0, 300.0, 1060.0, 20),  # tpot = 40 -> met (20 tok)
            (0.0, 450.0, 900.0, 10),  # tpot = 50 -> met (10 tok)
            (0.0, 600.0, 1360.0, 20),  # ttft = 600 > 500 -> miss
        ],
        busy_ms=2000.0,
    )
    # Round 2: 4 条请求中 2 条达标（req0=10, req1=20 tok; req2 TPOT、req3 TTFT 超标）
    # busy_ms = 2000 ms => attainment = 0.50, goodput_req_s = 1.0, goodput_tok_s = 15.0
    run2 = _make_schedule_run(
        [
            (0.0, 200.0, 560.0, 10),  # met (10 tok)
            (0.0, 300.0, 1060.0, 20),  # met (20 tok)
            (0.0, 450.0, 1000.0, 10),  # tpot = 61.1 > 50 -> miss
            (0.0, 600.0, 1360.0, 20),  # ttft = 600 > 500 -> miss
        ],
        busy_ms=2000.0,
    )
    # Candidate: 4 条全部达标 (60 tok / 2s = 30 tok/s)
    cand_run = _make_schedule_run(
        [
            (0.0, 150.0, 510.0, 10),
            (0.0, 200.0, 960.0, 20),
            (0.0, 250.0, 610.0, 10),
            (0.0, 300.0, 1060.0, 20),
        ],
        busy_ms=2000.0,
    )

    workload = WorkloadProfile(
        workload_id="w_slo",
        prompt_source=SyntheticPrompts(prompt_lens=(16, 16, 16, 16)),
        output_budgets=(10, 20, 10, 20),
        arrival_ms=(0.0, 0.0, 0.0, 0.0),
    )
    base_key = CaseKey(
        workload_id="w_slo",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=4,
    )
    cand_key = CaseKey(
        workload_id="w_slo",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=4,
        batching_policy="ragged-batch",
        token_budget=64,
    )

    base_res = SchedulerCaseResult.from_runs(base_key, workload, [run1, run2], slo=target)
    cand_res = SchedulerCaseResult.from_runs(
        cand_key, workload, [cand_run, cand_run], slo=target
    )
    no_slo_res = SchedulerCaseResult.from_runs(base_key, workload, [run1])

    assert base_res.slo_metrics is not None
    assert base_res.slo_metrics.attainment_rate.mean == pytest.approx(0.625)
    assert base_res.slo_metrics.goodput_req_s.mean == pytest.approx(1.25)
    assert base_res.slo_metrics.goodput_tok_s.mean == pytest.approx(17.5)
    assert "slo_att 62.5%" in base_res.format_summary()
    assert "goodput 17.5 tok/s" in base_res.format_summary()
    assert "slo_att" not in no_slo_res.format_summary()

    # 终端表格仅在存在 slo_metrics 时动态追加 SLO 三列
    plain_table = format_table([no_slo_res], suite_name="demo")
    assert "slo_attainment" not in plain_table
    slo_table = format_table([base_res, cand_res], suite_name="demo")
    headers = [c.strip() for c in slo_table.splitlines()[0].split("|")]
    assert "slo_attainment" in headers
    assert "goodput_req_s" in headers
    assert "goodput_tok_s" in headers

    # Comparison 点分路径直接提取 slo_metrics.attainment_rate / goodput_tok_s
    comp = Comparison(
        metrics=(
            ComparisonMetric("slo_metrics.attainment_rate", MetricKind.GAIN, "SLO-att"),
            ComparisonMetric("slo_metrics.goodput_tok_s", MetricKind.GAIN, "goodput"),
        ),
        group_by=(CaseDimension.WORKLOAD_ID,),
        baseline={CaseDimension.BATCHING_POLICY: "prefill-first"},
    )
    comparisons = compute_comparisons([base_res, cand_res], comp)
    assert len(comparisons) == 2
    by_name = {c.metric_name: c for c in comparisons}
    assert by_name["SLO-att"].baseline_value == pytest.approx(0.625)
    assert by_name["SLO-att"].candidate_value == pytest.approx(1.0)
    assert by_name["goodput"].baseline_value == pytest.approx(17.5)
    assert by_name["goodput"].candidate_value == pytest.approx(30.0)

    # Pydantic Schema 往返与 tidy 宽表列提升
    record = build_benchmark_record(
        SimpleNamespace(tag="v_slo", release_feature=None),
        _dummy_model_config(),
        "test-config",
        [base_res],
        {},
        {"gpu": "CPU"},
        HardwarePeakSpecs(None, None),
        None,
        {"commit": "deadbeef", "dirty": False},
        warmup=0,
        repeats=2,
        engine="scheduler",
        comparisons=comparisons,
    )
    validated = validate_benchmark_record(record.to_dict(), require_single_case=True)
    assert isinstance(validated, SchedulerBenchmarkRecord)
    v_slo = validated.cases[0].slo_metrics
    assert v_slo is not None
    assert v_slo.target.ttft_ms == pytest.approx(500.0)
    assert v_slo.target.tpot_ms == pytest.approx(50.0)
    assert v_slo.target.end_to_end_ms is None
    assert v_slo.attainment_rate.mean == pytest.approx(0.625)
    assert v_slo.goodput_tok_s.mean == pytest.approx(17.5)

    wide_df = records_to_wide_df([validated])
    assert wide_df["attainment_rate.mean"].iloc[0] == pytest.approx(0.625)
    assert wide_df["goodput_req_s.mean"].iloc[0] == pytest.approx(1.25)
    assert wide_df["goodput_tok_s.mean"].iloc[0] == pytest.approx(17.5)
