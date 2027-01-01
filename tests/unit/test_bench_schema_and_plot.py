"""bench.result 与 bench.plotting (Pydantic + Pandas + Seaborn) 单元测试。"""

import json
from pathlib import Path

import pytest

from mini_infra.bench.plotting.compare import (
    generate_comparison_table,
    plot_mode_comparison,
)
from mini_infra.bench.plotting.history import (
    load_results,
    plot_evolution_and_scaling,
    plot_profiling_and_optimization,
)
from mini_infra.bench.plotting.report import (
    format_environment_header,
    generate_profiling_summary,
    markdown_table,
)
from mini_infra.bench.plotting.tidy import (
    SCHEDULER_ONLY_PLOT_SPECS,
    SHARED_PLOT_SPECS,
    extract_primary_case,
    extract_version_and_tag,
    records_to_wide_df,
    resolve_plot_specs,
    resolve_record_label,
    wide_to_tidy_df,
)
from mini_infra.bench.result import (
    CaseKeyRecord,
    KVOffloadingConfigRecord,
    LockstepBenchmarkRecord,
    LockstepCaseRecord,
    OffloadingMetricsRecord,
    SchedulerBenchmarkRecord,
    SchedulerCaseRecord,
    load_benchmark_record,
    validate_benchmark_record,
)


def _make_single_case_scheduler_dict(
    tag: str,
    engine_config: str,
    makespan: float,
    ttft_p50: float,
    workload_id: str = "custom",
) -> dict:
    """构造单 Case 的 SchedulerBenchmarkRecord 字典供测试使用。"""

    def stat(v: float) -> dict[str, float]:
        return {
            "median": v,
            "mean": v,
            "std": 1.0,
            "min": v - 1.0,
            "p90": v + 0.5,
            "p95": v + 1.0,
            "p99": v + 1.5,
            "max": v + 2.0,
        }

    return {
        "schema_version": 1,
        "engine": "scheduler",
        "tag": tag,
        "release_feature": f"Scheduler {engine_config}",
        "engine_config": engine_config,
        "timestamp": "2099-12-31T23:59:59+0000",
        "git": {
            "commit": f"commit_{tag}",
            "branch": "main",
            "dirty": False,
            "message": "test",
        },
        "env": {"gpu": "NVIDIA L4", "torch": "2.14.1"},
        "peak_specs": {"bandwidth_gbs": 300.0, "tflops": 121.0},
        "model": {
            "model": "Qwen/Qwen3-0.6B",
            "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
            "dtype": "torch.bfloat16",
            "vocab_size": 151936,
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "tie_word_embeddings": True,
        },
        "model_cost": None,
        "config": {
            "warmup": 1,
            "repeats": 3,
            "model": "Qwen/Qwen3-0.6B",
            "dtype": "torch.bfloat16",
        },
        "correctness": {"passed": True},
        "suite": None,
        "cases": [
            {
                "workload_id": workload_id,
                "engine_config": engine_config,
                "num_total_requests": 8,
                "prompt_len": 128,
                "max_new_tokens": [8, 32, 8, 32, 8, 32, 8, 32],
                "repeats": 3,
                "warmup": 1,
                "max_running_requests": 4,
                "arrival_times_ms": 0.0,
                "e2e_wall_ms": stat(makespan),
                "e2e_model_ms": stat(makespan * 0.98),
                "throughput_tok_s": stat(160000.0 / makespan),
                "total_throughput_tok_s": stat(1184000.0 / makespan),
                "throughput_req_s": stat(8000.0 / makespan),
                "gpu_time_ratio": stat(0.98),
                "memory": {
                    "weights_mb": 1140.0,
                    "prefill_allocated_mb": 1200.0,
                    "peak_allocated_mb": 1260.0,
                    "dynamic_peak_mb": 120.0,
                    "peak_reserved_mb": 1300.0,
                    "fragmentation_mb": 40.0,
                    "kv_cache": {"peak_live_kv_cache_mb": 45.0},
                },
                "packing": {
                    "padding_efficiency": stat(1.0),
                    "slot_utilization": stat(0.85),
                    "running_capacity_utilization": stat(0.92),
                },
                "efficiency": {
                    "prefill_mfu": 0.35,
                    "decode_mfu": 0.05,
                    "decode_mbu": 0.65,
                },
                "schedule": {
                    "request_count": 8,
                    "max_running_requests": 4,
                    "makespan_ms": stat(makespan),
                    "busy_ms": stat(makespan * 0.99),
                    "cache_management_ms": stat(1.5),
                    "cache_management_fraction": stat(0.001),
                    "queue_ms_p50": stat(0.0),
                    "queue_ms_p95": stat(makespan * 0.3),
                    "ttft_ms_p50": stat(ttft_p50),
                    "ttft_ms_p95": stat(ttft_p50 * 4.0),
                    "end_to_end_ms_p50": stat(makespan * 0.5),
                    "end_to_end_ms_p95": stat(makespan),
                    "decode_tpot_ms_p50": stat(46.0),
                    "decode_tpot_ms_p95": stat(52.0),
                    "itl_ms_p50": stat(42.0),
                    "itl_ms_p95": stat(45.0),
                    "itl_ms_max": stat(50.0),
                },
                "repeat_samples": [],
                "sample_event_trace": [],
            }
        ],
    }


def test_existing_benchmark_json_files_validate():
    """验证仓库内所有基准 JSON 文件均通过 Pydantic Schema 校验，且 release 满足单 Case 约
    束，且 v1 与 archive_v0_synthetic 隔离加载。"""
    release_dir = Path("benchmarks/results/release")
    lockstep_files = sorted(release_dir.glob("*/evolution/lockstep.json"))
    assert len(lockstep_files) >= 4
    for p in lockstep_files:
        rec = load_benchmark_record(p, require_single_case=True)
        assert isinstance(rec, LockstepBenchmarkRecord)
        assert 1 <= len(rec.cases) <= 3
        for case in rec.cases:
            assert case.lockstep.ttft_ms.median > 0
            assert case.lockstep.tpot_ms.median > 0

    scheduler_files = sorted(release_dir.glob("*/evolution/scheduler.json"))
    assert len(scheduler_files) >= 11
    for p in scheduler_files:
        rec = load_benchmark_record(p, require_single_case=True)
        assert isinstance(rec, SchedulerBenchmarkRecord)
        assert 1 <= len(rec.cases) <= 3

    # 冻结历史归档 archive_v0_synthetic 保持原目录布局且不被 load_results 混入
    archive_files = sorted(
        (release_dir / "archive_v0_synthetic").glob("*/scheduler.json")
    )
    assert len(archive_files) >= 12
    for p in archive_files:
        rec = load_benchmark_record(p, require_single_case=True)
        assert isinstance(rec, SchedulerBenchmarkRecord)
    assert len(load_results(release_dir, engine="scheduler")) == len(scheduler_files)

    ref = load_benchmark_record(
        Path("benchmarks/golden/reference.json"), require_single_case=True
    )
    assert isinstance(ref, LockstepBenchmarkRecord | SchedulerBenchmarkRecord)

    eval_path = Path(
        "benchmarks/results/ablation/lockstep/serial-vs-fixed-batch-throughput/eval.json"
    )
    eval_rec = load_benchmark_record(eval_path)
    assert isinstance(eval_rec, LockstepBenchmarkRecord)
    assert len(eval_rec.cases) > 1
    with pytest.raises(ValueError, match="single-case"):
        load_benchmark_record(eval_path, require_single_case=True)


def test_resolve_plot_specs_and_tidy_df_boundary_awareness():
    """验证 resolve_plot_specs 在纯 Lockstep、纯 Scheduler 与跨越边界时的动态图表规格解析
    与字段对齐。"""
    lockstep_rec = load_benchmark_record(
        Path("benchmarks/results/release/v0.3.0/evolution/lockstep.json"),
        require_single_case=True,
    )
    sched_rec_1 = validate_benchmark_record(
        _make_single_case_scheduler_dict(
            "v0.4.0",
            "kv-cache+fixed-batching",
            2800.0,
            46.0,
            workload_id="fixed",
        ),
        require_single_case=True,
    )
    sched_rec_2 = validate_benchmark_record(
        _make_single_case_scheduler_dict(
            "v0.5.0",
            "kv-cache+continuous-batching",
            2100.0,
            44.0,
            workload_id="continuous",
        ),
        require_single_case=True,
    )
    assert isinstance(sched_rec_1, SchedulerBenchmarkRecord)

    # 1. 纯 Lockstep：包含 SHARED_PLOT_SPECS（含 tpot_ms），且 extract_primary_case 返回强
    #    类型记录
    lockstep_specs = resolve_plot_specs([lockstep_rec])
    assert lockstep_specs == list(SHARED_PLOT_SPECS)
    assert any(s.metric_key == "tpot_ms" for s in lockstep_specs)
    assert isinstance(extract_primary_case(lockstep_rec), LockstepCaseRecord)
    assert isinstance(extract_primary_case(sched_rec_1), SchedulerCaseRecord)

    # 2. 纯 Scheduler：共享 TTFT/TPOT 标明为 P50，加上 SCHEDULER_ONLY（含独立 ITL P50 /
    #    P95 / Max 及 makespan_ms 等），且不重复绘制第二个 TPOT 面板
    sched_specs = resolve_plot_specs([sched_rec_1, sched_rec_2])
    assert [s.metric_key for s in sched_specs] == [
        *[s.metric_key for s in SHARED_PLOT_SPECS],
        *[s.metric_key for s in SCHEDULER_ONLY_PLOT_SPECS],
    ]
    sched_by_key = {s.metric_key: s for s in sched_specs}
    assert sched_by_key["ttft_ms"].title == "TTFT P50 Latency (ms)"
    assert sched_by_key["tpot_ms"].title == "TPOT P50 Latency (ms/token)"
    assert sched_by_key["itl_ms_p50"].title == "ITL P50 Latency (ms/token)"
    assert "decode_tpot_ms_p50" not in sched_by_key
    assert "itl_ms_p95" in sched_by_key
    assert "makespan_ms" in sched_by_key

    # 3. 跨越 Lockstep <-> Scheduler 边界：仅保留严格同口径的共享指标（ttft_ms <->
    #    ttft_ms_p50，tpot_ms <-> decode_tpot_ms_p50，绝不用 itl_ms_p50 冒充 TPOT）
    cross_specs = resolve_plot_specs([lockstep_rec, sched_rec_2])
    assert [s.metric_key for s in cross_specs] == [
        s.metric_key for s in SHARED_PLOT_SPECS
    ]
    assert cross_specs[1].title == "TPOT (P50) Latency (ms/token)"
    assert not any(s.metric_key == "itl_ms_p50" for s in cross_specs)
    assert not any(s.metric_key == "itl_ms_p95" for s in cross_specs)

    wide_df = records_to_wide_df([lockstep_rec, sched_rec_2])
    assert len(wide_df) == len(lockstep_rec.cases) + len(sched_rec_2.cases)
    # 验证 Lockstep 的 ttft_ms 与 Scheduler 的 schedule.ttft_ms_p50 对齐在同一列
    # ttft_ms.median
    assert wide_df["ttft_ms.median"].notna().all()
    assert wide_df.loc[wide_df["engine"] == "scheduler", "ttft_ms.median"].iloc[
        0
    ] == pytest.approx(44.0)
    # 验证 Lockstep 的 tpot_ms 与 Scheduler 的 schedule.decode_tpot_ms_p50（46.0）而非
    # itl_ms_p50（42.0）对齐在同一列 tpot_ms.median
    assert wide_df["tpot_ms.median"].notna().all()
    assert wide_df.loc[wide_df["engine"] == "scheduler", "tpot_ms.median"].iloc[
        0
    ] == pytest.approx(46.0)
    # 旧版 Scheduler 记录若缺失 decode_tpot_ms_p50，绝不以 itl_ms_p50 顶替
    legacy_sched_dict = _make_single_case_scheduler_dict(
        "v0.4.0-legacy", "kv-cache+continuous-batching", 2100.0, 44.0
    )
    del legacy_sched_dict["cases"][0]["schedule"]["decode_tpot_ms_p50"]
    del legacy_sched_dict["cases"][0]["schedule"]["decode_tpot_ms_p95"]
    legacy_sched_rec = validate_benchmark_record(
        legacy_sched_dict, require_single_case=True
    )
    legacy_wide = records_to_wide_df([lockstep_rec, legacy_sched_rec])
    assert (
        legacy_wide.loc[legacy_wide["engine"] == "scheduler", "tpot_ms.median"]
        .isna()
        .all()
    )
    # 验证 slot_utilization 对齐
    assert wide_df["slot_utilization.median"].notna().all()

    tidy_df = wide_to_tidy_df(wide_df, cross_specs)
    assert set(tidy_df["metric_key"].unique()) == {
        s.metric_key for s in SHARED_PLOT_SPECS
    }


def test_plot_compare_and_history_end_to_end(tmp_path: Path):
    """验证 compare 与 history 在单 Case 约束下可生成 Markdown 表格与 Seaborn PNG 图表（含
    跨边界场景）。"""
    sched_fixed_path = tmp_path / "sched_fixed.json"
    sched_cont_path = tmp_path / "sched_cont.json"
    sched_fixed_path.write_text(
        json.dumps(
            _make_single_case_scheduler_dict(
                "v0.4.0-fixed",
                "kv-cache+fixed-batching",
                2800.0,
                46.0,
                workload_id="fixed",
            )
        ),
        encoding="utf-8",
    )
    sched_cont_path.write_text(
        json.dumps(
            _make_single_case_scheduler_dict(
                "v0.4.0-cont",
                "kv-cache+continuous-batching",
                2100.0,
                44.0,
                workload_id="continuous",
            )
        ),
        encoding="utf-8",
    )

    # 1. 纯 Scheduler 双文件单 Case 对比
    rec_fixed = load_benchmark_record(sched_fixed_path, require_single_case=True)
    rec_cont = load_benchmark_record(sched_cont_path, require_single_case=True)
    lbl_fixed = resolve_record_label(rec_fixed)
    lbl_cont = resolve_record_label(rec_cont)
    md_text = generate_comparison_table(rec_fixed, rec_cont, lbl_fixed, lbl_cont)
    assert "ITL P95 Latency (ms/token)" in md_text
    assert "Schedule Makespan (ms)" in md_text
    out_compare_png = tmp_path / "compare_sched.png"
    plot_mode_comparison(rec_fixed, rec_cont, lbl_fixed, lbl_cont, out_compare_png)
    assert out_compare_png.exists()

    # 2. 跨边界 (Lockstep vs Scheduler) 双文件单 Case 对比
    lockstep_path = Path("benchmarks/results/release/v0.3.0/evolution/lockstep.json")
    rec_lock = load_benchmark_record(lockstep_path, require_single_case=True)
    lbl_lock = resolve_record_label(rec_lock)
    cross_md = generate_comparison_table(rec_lock, rec_cont, lbl_lock, lbl_cont)
    assert "TTFT (P50) Latency (ms)" in cross_md
    assert "TPOT (P50) Latency (ms/token)" in cross_md
    assert "ITL P95 Latency (ms/token)" not in cross_md
    out_cross_png = tmp_path / "cross_compare.png"
    plot_mode_comparison(rec_lock, rec_cont, lbl_lock, lbl_cont, out_cross_png)
    assert out_cross_png.exists()

    # 3. History 跨边界演进图与表格
    hist_dir = tmp_path / "history_input"
    hist_dir.mkdir()
    for p in sorted(Path("benchmarks/results/release").glob("*/evolution/lockstep.json")):
        (hist_dir / f"{p.parents[1].name}_lockstep.json").write_text(
            p.read_text(encoding="utf-8"), encoding="utf-8"
        )
    (hist_dir / "zzzz_v0.4.0-cont.json").write_text(
        sched_cont_path.read_text(encoding="utf-8"), encoding="utf-8"
    )

    records = load_results(hist_dir)
    assert len(records) >= 5
    hist_md = markdown_table(records, records[0])
    assert "v0.4.0-cont" in hist_md
    assert "TPOT (ms)" in hist_md
    summary = generate_profiling_summary(records[-1])
    assert "v0.4.0-cont" in summary

    evo_png = tmp_path / "evolution.png"
    prof_png = tmp_path / "profiling.png"
    plot_evolution_and_scaling(records, records[0], evo_png)
    plot_profiling_and_optimization(records[-1], prof_png)
    assert evo_png.exists()
    assert prof_png.exists()

    # 4. 纯 Scheduler 历史剖析图（验证 memory.weights_mb 为空时自动回退
    #    baseline_allocated_mb）
    sched_records = load_results(Path("benchmarks/results/release"), engine="scheduler")
    sched_prof_png = tmp_path / "scheduler_profiling.png"
    plot_profiling_and_optimization(sched_records[-1], sched_prof_png)
    assert sched_prof_png.exists()


def test_history_figure_suptitles_use_model_name_without_category_or_baseline(
    tmp_path: Path, monkeypatch
):
    """验证演进图与剖析图总标题使用模型名，不含 mini-infra-qwen3 / Category /
    Baseline，且副标题经独立 subtitle 传递。"""
    import mini_infra.bench.plotting.history as history_mod

    captured_titles: list[str] = []
    captured_subtitles: list[str | None] = []
    orig_save_figure = history_mod.save_figure

    def _capture_save(fig, out_path, suptitle, **kwargs):
        captured_titles.append(suptitle)
        captured_subtitles.append(kwargs.get("subtitle"))
        return orig_save_figure(fig, out_path, suptitle, **kwargs)

    monkeypatch.setattr(history_mod, "save_figure", _capture_save)
    sched_records = load_results(Path("benchmarks/results/release"), engine="scheduler")
    plot_evolution_and_scaling(sched_records, sched_records[0], tmp_path / "evo.png")
    plot_profiling_and_optimization(sched_records[-1], tmp_path / "prof.png")

    assert len(captured_titles) == 2
    model_name = sched_records[-1].model.model
    for title in captured_titles:
        assert title.startswith(f"{model_name}: ")
        assert "mini-infra-qwen3" not in title
        assert "Category" not in title
        assert "Baseline" not in title
        assert "baseline" not in title.lower()
    for subtitle in captured_subtitles:
        assert subtitle is not None
        assert model_name in subtitle
        assert "median ± std" in subtitle


def test_scheduler_benchmark_record_with_comparisons_and_workload_id(
    tmp_path: Path,
):
    """验证含 comparisons 与 workload_id 的 Scheduler 记录在 Pydantic 与 Pandas 宽表中的往
    返完整性。"""
    data = _make_single_case_scheduler_dict(
        "v0.5.0-paged",
        "paged-kv-cache+continuous-batching",
        1800.0,
        40.0,
        workload_id="length_ratio_2048",
    )
    data["cases"][0]["repeat_samples"] = [
        {"makespan_ms": 1800.0, "peak_allocated_mb": 1234.5}
    ]
    data["comparisons"] = [
        {
            "baseline_key": {
                "workload_id": "length_ratio_2048",
                "caching_method": "dense-kv-cache",
                "batching_method": "continuous-batching",
                "max_running_requests": 8,
            },
            "candidate_key": {
                "workload_id": "length_ratio_2048",
                "caching_method": "paged-kv-cache",
                "batching_method": "continuous-batching",
                "max_running_requests": 8,
                "block_size": 16,
                "num_blocks": 100,
                "attention_backend": "flash",
                "cudagraph_mode": "full-decode",
            },
            "metric_path": "schedule_metrics.makespan_ms",
            "metric_name": "makespan",
            "kind": "speedup",
            "baseline_value": 2100.0,
            "candidate_value": 1800.0,
            "ratio": 0.8571,
            "relative_delta": -0.1429,
            "speedup": 1.1667,
            "formatted": "speedup 1.17x",
        }
    ]

    json_path = tmp_path / "paged_record.json"
    json_path.write_text(json.dumps(data), encoding="utf-8")

    rec = load_benchmark_record(json_path, require_single_case=True)
    assert isinstance(rec, SchedulerBenchmarkRecord)
    assert len(rec.cases) == 1
    assert rec.cases[0].workload_id == "length_ratio_2048"
    assert len(rec.cases[0].repeat_samples) == 1
    assert rec.cases[0].repeat_samples[0]["peak_allocated_mb"] == 1234.5
    assert len(rec.comparisons) == 1
    comp = rec.comparisons[0]
    assert comp.baseline_key.workload_id == "length_ratio_2048"
    assert comp.speedup == 1.1667
    assert comp.metric_name == "makespan"
    assert comp.candidate_key.block_size == 16
    assert comp.candidate_key.attention_backend == "flash"
    assert comp.candidate_key.cudagraph_mode == "full-decode"
    assert comp.baseline_key.cudagraph_mode is None

    wide_df = records_to_wide_df([rec])
    assert "workload_id" in wide_df.columns
    assert wide_df["workload_id"].iloc[0] == "length_ratio_2048"


def test_gpu_info_includes_host_environment_fields(
    monkeypatch: pytest.MonkeyPatch,
):
    """验证 gpu_info 返回宿主机 CPU、系统内存、OS 平台与 CUDA 分配器配置。"""
    from types import SimpleNamespace

    import torch

    from mini_infra.bench.env import gpu_info

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device=0: SimpleNamespace(
            name="Fake GPU", total_memory=24 * 1024**3, major=8, minor=9
        ),
    )
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    info = gpu_info(0)
    assert info["gpu"] == "Fake GPU"
    assert info["total_memory_mb"] == 24 * 1024.0
    assert info["compute_capability"] == "8.9"
    assert "triton" in info
    assert isinstance(info["cpu"], str) and len(info["cpu"]) > 0
    assert info["system_memory_mb"] is None or info["system_memory_mb"] > 0
    assert isinstance(info["platform"], str) and len(info["platform"]) > 0
    assert info["cuda_alloc_conf"] == "expandable_segments:True"


def test_mixed_legacy_and_step_metric_scheduler_records_plot_and_report(
    tmp_path: Path,
):
    """新旧 Scheduler 记录混合：旧记录缺失迭代调度步数类指标时，宽表 / Tidy / 对比 / 报告
    与绘图均不报错。"""
    legacy = _make_single_case_scheduler_dict(
        "v0.6.0", "paged-kv-cache+continuous-batching+mrr=4", 2100.0, 44.0
    )
    budget_config = (
        "paged-kv-cache+continuous-batching+mrr=4+token-budget(token_budget=256)"
    )
    current = _make_single_case_scheduler_dict("dev", budget_config, 2200.0, 60.0)
    schedule = current["cases"][0]["schedule"]
    for key, value in (
        ("scheduler_ms", 1.2),
        ("initial_remote_kv_wait_ms_p50", 4.5),
        ("initial_remote_kv_wait_ms_p95", 9.0),
        ("prefill_ms_p50", 18.0),
        ("prefill_ms_p95", 36.0),
        ("num_prefill_steps", 6.0),
        ("num_decode_steps", 40.0),
        ("num_mixed_steps", 4.0),
        ("max_consecutive_prefill_steps", 1.0),
        ("num_oversize_prefill_steps", 2.0),
        ("num_prefill_chunks", 9.0),
        ("max_prefill_step_tokens", 256.0),
        ("max_prefill_step_ms", 31.5),
        ("mean_decode_step_ms", 8.2),
        ("mean_mixed_step_ms", 19.6),
        ("host_submit_ms", 19.4),
        ("mean_decode_host_submit_ms", 0.25),
        ("mean_mixed_host_submit_ms", 1.8),
        ("num_preemptions", 2.0),
        ("num_recomputed_tokens", 96.0),
    ):
        schedule[key] = {"median": value, "mean": value}
    schedule["itl_ms_max"] = {"median": 120.0, "mean": 120.0}

    rec_legacy = validate_benchmark_record(legacy, require_single_case=True)
    rec_current = validate_benchmark_record(current, require_single_case=True)
    assert isinstance(rec_legacy, SchedulerBenchmarkRecord)
    assert isinstance(rec_current, SchedulerBenchmarkRecord)
    assert rec_legacy.cases[0].schedule.initial_remote_kv_wait_ms_p50 is None
    assert rec_current.cases[0].schedule.initial_remote_kv_wait_ms_p50 is not None
    assert rec_legacy.cases[0].schedule.prefill_ms_p50 is None
    assert rec_current.cases[0].schedule.prefill_ms_p50 is not None
    assert rec_legacy.cases[0].schedule.max_consecutive_prefill_steps is None
    assert rec_current.cases[0].schedule.max_consecutive_prefill_steps is not None
    assert rec_legacy.cases[0].schedule.max_prefill_step_ms is None
    assert rec_current.cases[0].schedule.max_prefill_step_ms is not None
    assert rec_legacy.cases[0].schedule.mean_decode_step_ms is None
    assert rec_current.cases[0].schedule.mean_decode_step_ms is not None
    assert rec_legacy.cases[0].schedule.mean_mixed_step_ms is None
    assert rec_current.cases[0].schedule.mean_mixed_step_ms is not None
    assert rec_legacy.cases[0].schedule.host_submit_ms is None
    assert rec_current.cases[0].schedule.host_submit_ms is not None
    assert rec_legacy.cases[0].schedule.mean_decode_host_submit_ms is None
    assert rec_current.cases[0].schedule.mean_decode_host_submit_ms is not None
    assert rec_legacy.cases[0].schedule.mean_mixed_host_submit_ms is None
    assert rec_current.cases[0].schedule.mean_mixed_host_submit_ms is not None
    assert rec_legacy.cases[0].schedule.num_preemptions is None
    assert rec_current.cases[0].schedule.num_preemptions is not None
    assert rec_legacy.cases[0].schedule.num_recomputed_tokens is None
    assert rec_current.cases[0].schedule.num_recomputed_tokens is not None

    wide_df = records_to_wide_df([rec_legacy, rec_current])
    assert wide_df["host_submit_ms.median"].isna().iloc[0]
    assert wide_df["host_submit_ms.median"].iloc[1] == pytest.approx(19.4)
    assert wide_df["mean_decode_host_submit_ms.median"].isna().iloc[0]
    assert wide_df["mean_decode_host_submit_ms.median"].iloc[1] == pytest.approx(0.25)
    assert wide_df["mean_mixed_step_ms.median"].isna().iloc[0]
    assert wide_df["mean_mixed_step_ms.median"].iloc[1] == pytest.approx(19.6)
    assert wide_df["mean_mixed_host_submit_ms.median"].isna().iloc[0]
    assert wide_df["mean_mixed_host_submit_ms.median"].iloc[1] == pytest.approx(1.8)
    assert wide_df["num_preemptions.median"].isna().iloc[0]
    assert wide_df["num_preemptions.median"].iloc[1] == pytest.approx(2.0)
    assert wide_df["num_recomputed_tokens.median"].isna().iloc[0]
    assert wide_df["num_recomputed_tokens.median"].iloc[1] == pytest.approx(96.0)
    assert wide_df["initial_remote_kv_wait_ms_p50.median"].isna().iloc[0]
    assert wide_df["initial_remote_kv_wait_ms_p50.median"].iloc[1] == pytest.approx(4.5)
    assert wide_df["prefill_ms_p50.median"].isna().iloc[0]
    assert wide_df["prefill_ms_p50.median"].iloc[1] == pytest.approx(18.0)
    assert wide_df["max_consecutive_prefill_steps.median"].isna().iloc[0]
    assert wide_df["max_consecutive_prefill_steps.median"].iloc[1] == pytest.approx(1.0)
    tidy = wide_to_tidy_df(wide_df, resolve_plot_specs([rec_legacy, rec_current]))
    itl_max = (
        tidy[tidy["metric_key"] == "itl_ms_max"]
        .sort_values("order_idx")["median"]
        .tolist()
    )
    assert itl_max == pytest.approx([50.0, 120.0])

    md = generate_comparison_table(rec_legacy, rec_current, "legacy", "token-budget")
    assert "ITL Max Latency (ms/token)" in md
    assert "**0.42x**" in md  # 耗时类指标按 base / target 计算：50 / 120
    plot_mode_comparison(
        rec_legacy,
        rec_current,
        "legacy",
        "token-budget",
        tmp_path / "mixed.png",
    )
    assert (tmp_path / "mixed.png").exists()
    assert "token-budget" in markdown_table([rec_legacy, rec_current], rec_legacy)

    current_summary = generate_profiling_summary(rec_current)
    assert "**Prefill 延迟**：P50 = `18.0 ms`，P95 = `36.0 ms`" in current_summary
    assert "最长连续 Prefill `1` 步" in current_summary
    assert "oversize prefill `2` 次" in current_summary
    assert "共 `9` 个 Prompt chunk" in current_summary
    assert "最长 Prefill 步 `31.50 ms`" in current_summary
    # 摘要只呈现客观实测指标，不输出硬编码的下一步优化建议
    for forbidden in ("下一步核心演进方向", "建议引入", "优先优化行动", "建议实施"):
        assert forbidden not in current_summary
    legacy_summary = generate_profiling_summary(rec_legacy)
    assert "**Prefill 延迟**" not in legacy_summary
    assert "迭代调度步数" not in legacy_summary

    # 验证 Lockstep 剖析摘要同样只呈现客观模块占比、MBU/GPU Busy 与 Top Kernel
    lockstep_rec = load_results(Path("benchmarks/results/release"), engine="lockstep")[-1]
    lockstep_summary = generate_profiling_summary(lockstep_rec)
    assert "### 1. 架构模块耗时占比" in lockstep_summary
    assert "GPU 忙碌比例（GPU Busy）" in lockstep_summary
    for forbidden in ("下一步核心演进方向", "建议引入", "优先优化行动", "建议实施"):
        assert forbidden not in lockstep_summary


def test_evolution_plot_version_only_xticks_and_tag_legend_panel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """验证演进图横轴仅显示简短版本号，并在空白面板渲染版本号与特性 Tag 对照表（含 >10 版
    本双列回退）。"""
    import matplotlib.pyplot as plt
    from matplotlib.table import Table

    captured_figs = []
    orig_close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: captured_figs.append(fig))

    try:
        records_raw = []
        for release_idx in range(12):
            ver = "baseline" if release_idx == 0 else f"v0.{release_idx}.0"
            rec_dict = _make_single_case_scheduler_dict(
                ver,
                "paged-kv-cache+continuous-batching",
                2000.0 - release_idx * 50.0,
                45.0 - release_idx * 0.5,
            )
            rec_dict["release_feature"] = f"feature-{release_idx}"
            rec_dict["git"]["dirty"] = release_idx == 0
            records_raw.append(
                validate_benchmark_record(rec_dict, require_single_case=True)
            )

        assert extract_version_and_tag(records_raw[0]) == ("baseline", "feature-0*")
        assert extract_version_and_tag(records_raw[1]) == ("v0.1.0", "feature-1")

        out_png = tmp_path / "evo_legend.png"
        plot_evolution_and_scaling(records_raw, records_raw[0], out_png)
        assert out_png.exists()
        assert len(captured_figs) == 1

        fig = captured_figs[0]
        expected_versions = [
            "baseline" if release_idx == 0 else f"v0.{release_idx}.0"
            for release_idx in range(12)
        ]
        # 数据子图横轴仅保留版本号，不含特性 Tag 字符串
        first_data_ax = fig.axes[0]
        tick_texts = [t.get_text() for t in first_data_ax.get_xticklabels()]
        assert tick_texts == expected_versions

        # 最后一个有效面板包含 Version -> Release Tag 对照表
        tables = [
            child
            for ax in fig.axes
            for child in ax.get_children()
            if isinstance(child, Table)
        ]
        assert len(tables) == 1
        cell_texts = {
            cell.get_text().get_text() for cell in tables[0].get_celld().values()
        }
        assert "baseline" in cell_texts
        assert "feature-0*" in cell_texts
        assert "v0.11.0" in cell_texts
        assert "feature-11" in cell_texts
    finally:
        for fig in captured_figs:
            orig_close(fig)


def test_legacy_scheduler_records_without_tpot_skip_empty_panel_and_column(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """全部缺失 decode_tpot_ms_p50 的旧版 Scheduler 记录绘图不留空面板、
    汇总表不生成全空 TPOT 列。"""
    import matplotlib.pyplot as plt

    captured_figs = []
    orig_close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: captured_figs.append(fig))

    try:
        legacy_records = []
        for tag, makespan in (("baseline", 2400.0), ("v0.4.0", 1800.0)):
            d = _make_single_case_scheduler_dict(
                tag, "dense-kv-cache+continuous-batching", makespan, 40.0
            )
            del d["cases"][0]["schedule"]["decode_tpot_ms_p50"]
            del d["cases"][0]["schedule"]["decode_tpot_ms_p95"]
            legacy_records.append(validate_benchmark_record(d, require_single_case=True))

        md = markdown_table(legacy_records, legacy_records[0])
        assert "TPOT P50 (ms)" not in md
        assert "ITL P95 (ms)" in md

        out_png = tmp_path / "legacy_evo.png"
        plot_evolution_and_scaling(legacy_records, legacy_records[0], out_png)
        assert out_png.exists()
        titles = [ax.get_title() for ax in captured_figs[0].axes if ax.get_title()]
        assert "1. TTFT P50 Latency (ms)" in titles
        assert not any("TPOT" in t for t in titles)
        assert any("ITL P50 Latency (ms/token)" in t for t in titles)
        # 确认前 15 个数据子图连续编号且无空白跳过
        assert titles[1].startswith("2. Output Throughput")
    finally:
        for fig in captured_figs:
            orig_close(fig)


def test_legacy_scheduler_records_without_tpot_omit_empty_panel_and_column(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """全部缺失 decode_tpot_ms_p50 的旧版 Scheduler 归档：跳过空 TPOT 面板（不留空白槽），
    同时正常绘制 ITL P50/P95/Max 且 Markdown 表不输出全 — 的 TPOT 列。"""
    import matplotlib.pyplot as plt

    captured_figs = []
    orig_close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: captured_figs.append(fig))

    try:
        legacy_recs = []
        for tag, makespan in (("baseline", 2400.0), ("v0.14.0", 600.0)):
            d = _make_single_case_scheduler_dict(
                tag, "paged-kv-cache+continuous-batching", makespan, 40.0
            )
            del d["cases"][0]["schedule"]["decode_tpot_ms_p50"]
            del d["cases"][0]["schedule"]["decode_tpot_ms_p95"]
            legacy_recs.append(validate_benchmark_record(d, require_single_case=True))

        md = markdown_table(legacy_recs, legacy_recs[0])
        assert "TPOT P50 (ms)" not in md
        assert "ITL P95 (ms)" in md

        out_png = tmp_path / "legacy_evo.png"
        plot_evolution_and_scaling(legacy_recs, legacy_recs[0], out_png)
        assert out_png.exists()
        assert len(captured_figs) == 1

        titles = [ax.get_title() for ax in captured_figs[0].axes if ax.axison]
        assert "1. TTFT P50 Latency (ms)" in titles
        assert not any("TPOT" in t for t in titles)
        assert any("ITL P50 Latency (ms/token)" in t for t in titles)
        # 面板编号连续（无被隐藏的空洞跳号）
        numbered = [t for t in titles if t and t[0].isdigit()]
        assert [int(t.split(".", 1)[0]) for t in numbered] == list(
            range(1, len(numbered) + 1)
        )
    finally:
        for fig in captured_figs:
            orig_close(fig)


def test_profiling_whitebox_anatomy_and_conditional_feature_panels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """验证白盒剖析图已剔除黑盒重复延迟面板，全宽展示 Step Trace，并按激活状态条件渲染
    第 3 行 Active Feature Diagnostics（0 / 1 / 5 特性组合及 Paged 无 Prefix 场景）。"""
    import matplotlib.pyplot as plt

    captured_figs = []
    orig_close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: captured_figs.append(fig))

    try:
        # 1. 无激活 Feature（基础 Dense）：仅白盒 Row 1（时间归因+显存）+ Row 2（Trace），
        #    无黑盒延迟柱图、无 Feature 面板
        plain_dict = _make_single_case_scheduler_dict(
            "v0.4.0", "dense-kv-cache+continuous-batching", 2000.0, 42.0
        )
        plain_dict["cases"][0]["memory"]["kv_cache"]["cache_realign_moved_bytes"] = (
            12 * 1024 * 1024
        )
        plain_dict["cases"][0]["sample_event_trace"] = [
            {
                "phase": "prefill",
                "step_ms": 60.0,
                "num_active_requests": 2,
                "num_generated_tokens": 2,
            },
            {
                "phase": "decode",
                "step_ms": 40.0,
                "num_active_requests": 2,
                "num_generated_tokens": 2,
            },
        ]
        plot_profiling_and_optimization(plain_dict, tmp_path / "prof_plain.png")
        plain_titles = [ax.get_title() for ax in captured_figs[-1].axes if ax.get_title()]
        assert any(
            "1. Step Phase Breakdown & Wall-Time Attribution" in t for t in plain_titles
        )
        assert any("2. Current Release Memory Breakdown" in t for t in plain_titles)
        assert any("3. Iteration Step Trace" in t for t in plain_titles)
        assert not any("Request Latency" in t for t in plain_titles)
        assert not any("Token Latency" in t for t in plain_titles)
        assert not any("Feature:" in t for t in plain_titles)
        assert "Dense 扩容/重排累计搬移 **12.0 MiB**" in generate_profiling_summary(
            plain_dict
        )

        # 2. Paged KV Cache（关闭 Prefix Caching）：渲染 Panel 4 Paged KV Cache
        paged_only_dict = _make_single_case_scheduler_dict(
            "v0.5.0",
            "paged-kv-cache(block_size=16)+continuous-batching",
            1750.0,
            30.0,
        )
        paged_only_case = paged_only_dict["cases"][0]
        paged_only_case["paged_cache_config"] = {
            "block_size": 16,
            "num_blocks": 64,
            "prefix_caching": False,
        }
        paged_only_case["memory"]["kv_cache"]["peak_kv_cache_pool_mb"] = 128.0
        paged_only_case["memory"]["kv_cache"]["paged_cache"] = {
            "block_size": 16,
            "bytes_per_block": 2097152,
            "num_blocks": 64,
            "peak_used_blocks": 40,
            "block_cold_allocation_count": 30,
            "block_reuse_count": 70,
            "block_release_count": 100,
            "prefix_cache_block_eviction_count": 0,
            "prefix_cache_queried_tokens": 0,
            "initial_prefix_cache_hit_tokens": 0,
            "mean_block_utilization": 0.91,
        }
        plot_profiling_and_optimization(paged_only_dict, tmp_path / "prof_paged.png")
        paged_titles = [ax.get_title() for ax in captured_figs[-1].axes if ax.get_title()]
        assert "4. Feature: Paged KV Cache" in paged_titles
        assert sum("Feature:" in t for t in paged_titles) == 1

        # 3. 启用 Prefix Caching（含非零命中）：合并升级为 Paged KV & Prefix Caching
        pc_dict = json.loads(json.dumps(paged_only_dict))
        pc_dict["tag"] = "v0.8.0"
        pc_dict["engine_config"] = (
            "paged-kv-cache(block_size=16,prefix_caching)+continuous-batching"
        )
        pc_case = pc_dict["cases"][0]
        pc_case["engine_config"] = pc_dict["engine_config"]
        pc_case["paged_cache_config"]["prefix_caching"] = True
        pc_case["memory"]["kv_cache"]["paged_cache"][
            "prefix_cache_block_eviction_count"
        ] = 5
        pc_case["memory"]["kv_cache"]["paged_cache"]["prefix_cache_queried_tokens"] = 1000
        pc_case["memory"]["kv_cache"]["paged_cache"][
            "initial_prefix_cache_hit_tokens"
        ] = 600
        plot_profiling_and_optimization(pc_dict, tmp_path / "prof_pc.png")
        pc_titles = [ax.get_title() for ax in captured_figs[-1].axes if ax.get_title()]
        assert "4. Feature: Paged KV & Prefix Caching" in pc_titles
        assert sum("Feature:" in t for t in pc_titles) == 1

        # 4. 全部 5 类 Feature 同时激活（Paged+Prefix + Ragged Batch + Speculative +
        #    CUDA Graph + Preemption）
        full_dict = json.loads(json.dumps(pc_dict))
        full_dict["engine_config"] = (
            "paged-kv-cache(block_size=16,prefix_caching)+continuous-batching"
            "+ragged-batch(token_budget=512)+cuda-graph(full-and-piecewise)"
        )
        full_case = full_dict["cases"][0]
        full_case["engine_config"] = full_dict["engine_config"]
        full_case["schedule"]["num_preemptions"] = {"median": 3.0, "mean": 3.0}
        full_case["schedule"]["num_recomputed_tokens"] = {"median": 128.0, "mean": 128.0}
        full_case["schedule"]["num_computed_prompt_tokens"] = {
            "median": 400.0,
            "mean": 400.0,
        }
        full_case["schedule"]["max_prefill_step_tokens"] = {"median": 480.0}
        full_case["schedule"]["max_prefill_step_ms"] = {"median": 95.0}
        full_case["schedule"]["num_prefill_chunks"] = {"median": 18.0}
        full_case["schedule"]["num_mixed_steps"] = {"median": 12.0}
        full_case["schedule"]["mean_decode_step_ms"] = {"median": 40.0, "mean": 40.0}
        full_case["schedule"]["mean_decode_host_submit_ms"] = {
            "median": 0.4,
            "mean": 0.4,
        }
        full_case["schedule"]["itl_ms_p50"] = {"median": 0.0, "mean": 0.0}
        full_case["cudagraph_capture_profile"] = {
            "cudagraph_mode": "full-and-piecewise",
            "captured_batch_sizes": [1, 2, 4],
            "capture_ms": 1200.0,
            "capture_allocated_bytes": 0,
            "capture_reserved_bytes": 0,
            "static_buffer_bytes": 16384,
            "piecewise": {
                "captured_token_sizes": [1, 2, 4, 8],
                "num_segments": 29,
                "workspace_bytes": 8388608,
            },
        }
        full_case["speculative_metrics"] = {
            "num_speculative_tokens": 3,
            "num_request_verify_events": {"median": 20.0},
            "num_proposed_tokens": {"median": 60.0},
            "num_accepted_tokens": {"median": 36.0},
            "acceptance_rate": {"median": 0.6},
            "mean_accepted_tokens_per_round": {"median": 1.8},
            "mean_acceptance_length": {"median": 2.8},
            "num_accepted_tokens_per_pos": [
                {"median": 16.0},
                {"median": 12.0},
                {"median": 8.0},
            ],
            "num_proposed_tokens_per_pos": [
                {"median": 20.0},
                {"median": 20.0},
                {"median": 20.0},
            ],
            "acceptance_rate_per_pos": [
                {"median": 0.8, "std": 0.02},
                {"median": 0.6, "std": 0.03},
                {"median": 0.4, "std": 0.04},
            ],
            "num_draft_forward_steps": {"median": 60.0},
            "num_target_verify_steps": {"median": 20.0},
            "draft_model_ms": {"median": 300.0},
            "draft_prepare_ms": {"median": 10.0},
            "draft_kv_cache_pool_bytes": 67108864,
        }
        plot_profiling_and_optimization(full_dict, tmp_path / "prof_full.png")
        full_titles = [ax.get_title() for ax in captured_figs[-1].axes if ax.get_title()]
        assert "4. Feature: Paged KV & Prefix Caching" in full_titles
        assert "5. Feature: Batching Policy (ragged-batch)" in full_titles
        assert "6. Feature: Speculative Decoding (k=3)" in full_titles
        assert "7. Feature: CUDA Graph" in full_titles
        assert "8. Feature: Preemption (Recompute)" in full_titles

        # 验证白盒剖析摘要同步覆盖 Prefix Caching、CUDA Graph 与 Speculative c 比值
        summary = generate_profiling_summary(full_dict)
        assert "**Prefix Caching**" in summary
        assert "Token 命中率 `60.0%`" in summary
        assert "**CUDA Graph（`full-and-piecewise`）**" in summary
        assert "Decode Host Submit `0.40 ms`" in summary
        assert "Draft/Target 单步比 `c=" in summary
        assert "Draft Prep `10.0 ms`" in summary

        env_md = format_environment_header(full_dict, plain_dict)
        assert "Experiment Environment & Methodology" in env_md
        assert "Qwen/Qwen3-0.6B" in env_md
        assert "NVIDIA L4" in env_md
        assert "PyTorch `2.14.1`" in env_md
        assert "✅ Passed" in env_md
        assert "Baseline:" in env_md
    finally:
        for fig in captured_figs:
            orig_close(fig)


def test_real_history_records_render_profiling_cleanly(tmp_path: Path):
    """验证仓库内全部历史 Scheduler / Lockstep 归档记录均可无报错生成新剖析图。"""
    sched_records = load_results(Path("benchmarks/results/release"), engine="scheduler")
    for rec in sched_records:
        out_png = tmp_path / f"sched_{rec.tag}.png"
        plot_profiling_and_optimization(rec, out_png)
        assert out_png.exists()

    lockstep_records = load_results(Path("benchmarks/results/release"), engine="lockstep")
    out_lock_png = tmp_path / f"lock_{lockstep_records[-1].tag}.png"
    plot_profiling_and_optimization(lockstep_records[-1], out_lock_png)
    assert out_lock_png.exists()


def test_phase2_metrics_schema_plotting_and_legacy_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """验证阶段二新增指标（P99、Total Throughput、Block Fill、CUDA Graph 路径步数、
    Step 级 Draft 耗时）端到端通过 Schema / 绘图 / 报表，且兼容缺失字段的历史记录。"""
    import warnings

    import matplotlib.pyplot as plt

    def stat(v: float) -> dict[str, float]:
        return {"median": v, "mean": v, "std": 0.5, "min": v, "max": v}

    p2_dict = _make_single_case_scheduler_dict(
        "v0.16.0",
        "paged-kv-cache(block_size=16,prefix_caching)+continuous-batching"
        "+ragged-batch(256)+cuda-graph(full-and-piecewise)+speculative(3)",
        1400.0,
        22.0,
    )
    case_d = p2_dict["cases"][0]
    case_d["paged_cache_config"] = {
        "block_size": 16,
        "num_blocks": 64,
        "prefix_caching": True,
    }
    case_d["memory"]["kv_cache"]["peak_kv_cache_pool_mb"] = 128.0
    case_d["memory"]["kv_cache"]["paged_cache"] = {
        "block_size": 16,
        "bytes_per_block": 2097152,
        "num_blocks": 64,
        "peak_used_blocks": 40,
        "block_cold_allocation_count": 30,
        "block_reuse_count": 70,
        "block_release_count": 100,
        "prefix_cache_block_eviction_count": 2,
        "prefix_cache_queried_tokens": 1000,
        "initial_prefix_cache_hit_tokens": 500,
        "mean_block_utilization": 0.875,
    }
    sched = case_d["schedule"]
    sched["queue_ms_p99"] = stat(480.0)
    sched["initial_remote_kv_wait_ms_p50"] = stat(5.0)
    sched["initial_remote_kv_wait_ms_p95"] = stat(12.0)
    sched["initial_remote_kv_wait_ms_p99"] = stat(15.0)
    sched["prefill_ms_p50"] = stat(20.0)
    sched["prefill_ms_p95"] = stat(45.0)
    sched["prefill_ms_p99"] = stat(55.0)
    sched["ttft_ms_p99"] = stat(105.0)
    sched["end_to_end_ms_p99"] = stat(1480.0)
    sched["decode_tpot_ms_p99"] = stat(58.0)
    sched["itl_ms_p99"] = stat(48.0)
    sched["mean_decode_step_ms"] = stat(32.0)
    sched["mean_decode_host_submit_ms"] = stat(0.35)
    sched["mean_mixed_step_ms"] = stat(45.0)
    sched["mean_mixed_host_submit_ms"] = stat(0.80)
    sched["max_prefill_step_tokens"] = stat(240.0)
    sched["mean_prefill_step_tokens"] = stat(180.0)
    sched["max_prefill_step_ms"] = stat(48.0)
    sched["num_prefill_chunks"] = stat(12.0)
    sched["num_full_cudagraph_steps"] = stat(24.0)
    sched["num_piecewise_cudagraph_steps"] = stat(6.0)
    sched["num_eager_steps"] = stat(2.0)
    sched["cudagraph_padding_efficiency"] = stat(0.875)
    sched["num_split_kv_decode_steps"] = stat(18.0)
    sched["mean_decode_num_splits"] = stat(3.25)
    case_d["cudagraph_capture_profile"] = {
        "cudagraph_mode": "full-and-piecewise",
        "captured_batch_sizes": [1, 2, 4],
        "capture_ms": 950.0,
        "capture_allocated_bytes": 0,
        "capture_reserved_bytes": 0,
        "static_buffer_bytes": 16384,
        "piecewise": {
            "captured_token_sizes": [1, 2, 4, 8],
            "num_segments": 29,
            "workspace_bytes": 8388608,
        },
    }
    case_d["speculative_metrics"] = {
        "num_speculative_tokens": 3,
        "num_request_verify_events": stat(20.0),
        "num_proposed_tokens": stat(60.0),
        "num_accepted_tokens": stat(39.0),
        "acceptance_rate": stat(0.65),
        "all_accepted_rate": stat(0.35),
        "mean_accepted_tokens_per_round": stat(1.95),
        "mean_acceptance_length": stat(2.95),
        "num_accepted_tokens_per_pos": [stat(16.0), stat(13.0), stat(10.0)],
        "num_proposed_tokens_per_pos": [stat(20.0), stat(20.0), stat(20.0)],
        "acceptance_rate_per_pos": [stat(0.80), stat(0.65), stat(0.50)],
        "num_draft_forward_steps": stat(60.0),
        "num_target_verify_steps": stat(20.0),
        "draft_model_ms": stat(260.0),
        "draft_prepare_ms": stat(8.0),
        "draft_kv_cache_pool_bytes": 67108864,
    }
    case_d["sample_event_trace"] = [
        {
            "phase": "prefill",
            "step_ms": 48.0,
            "model_ms": 46.0,
            "draft_model_ms": 6.0,
            "cudagraph_mode": "none",
            "num_active_requests": 2,
            "num_generated_tokens": 2,
        },
        {
            "phase": "mixed",
            "step_ms": 44.0,
            "model_ms": 42.0,
            "draft_model_ms": 10.0,
            "cudagraph_mode": "piecewise",
            "num_active_requests": 4,
            "num_generated_tokens": 8,
        },
        {
            "phase": "decode",
            "step_ms": 34.0,
            "model_ms": 33.0,
            "draft_model_ms": 11.0,
            "cudagraph_mode": "full-decode",
            "num_active_requests": 4,
            "num_generated_tokens": 11,
        },
    ]

    validated = validate_benchmark_record(p2_dict, require_single_case=True)
    assert isinstance(validated, SchedulerBenchmarkRecord)
    v_case = validated.cases[0]
    assert v_case.total_throughput_tok_s is not None
    assert v_case.schedule.ttft_ms_p99 is not None
    assert v_case.schedule.num_full_cudagraph_steps is not None
    assert v_case.schedule.cudagraph_padding_efficiency is not None
    assert v_case.schedule.mean_prefill_step_tokens is not None
    assert v_case.schedule.num_split_kv_decode_steps is not None
    assert v_case.schedule.mean_decode_num_splits is not None
    assert v_case.speculative_metrics is not None
    assert v_case.speculative_metrics.all_accepted_rate is not None
    assert v_case.memory.kv_cache.paged_cache is not None
    assert v_case.memory.kv_cache.paged_cache.mean_block_utilization == pytest.approx(
        0.875
    )

    wide_df = records_to_wide_df([validated])
    assert "total_throughput_tok_s.median" in wide_df.columns
    assert "ttft_ms_p99.median" in wide_df.columns
    assert "num_full_cudagraph_steps.median" in wide_df.columns
    assert "cudagraph_padding_efficiency.median" in wide_df.columns
    assert "mean_prefill_step_tokens.median" in wide_df.columns
    assert "num_split_kv_decode_steps.median" in wide_df.columns
    assert "mean_decode_num_splits.median" in wide_df.columns

    # Markdown 表格与诊断文本同步包含总吞吐、P99、MFU/MBU、CUDA Graph 分派与 Block Fill
    md_tbl = markdown_table([validated], validated)
    assert "总吞吐 (tok/s)" in md_tbl
    summary = generate_profiling_summary(validated)
    assert "硬件屋顶线利用率" in summary
    assert "Decode MBU `65.0%`（Target 纯模型口径）" in summary
    assert "P50 / P95 / P99" in summary
    assert "P99 = `105.0 ms`" in summary
    assert "单步均值 `180.0` token" in summary
    assert "（全中率 `35.0%`）" in summary
    assert "步级分派：Full `24` (75%) / Piecewise `6` (19%) / Eager `2` (6%)" in summary
    assert "分桶 Padding 有效率 `87.5%`" in summary
    assert "FlashAttention Split-KV（Decode）" in summary
    assert "触发 Split-KV `18` 步，Decode 平均分片数 `3.25`" in summary
    assert "Block Fill）为 **87.5%**" in summary

    # 零 Matplotlib UserWarning，正确渲染 4 个 Feature（2x2）、Step Dispatch 与 Draft 堆叠
    captured_figs: list = []
    orig_close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: captured_figs.append(fig))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            plot_profiling_and_optimization(validated, tmp_path / "prof_p2.png")
        titles = [ax.get_title() for ax in captured_figs[-1].axes if ax.get_title()]
        assert "4. Feature: Paged KV & Prefix Caching" in titles
        assert "5. Feature: Batching Policy (ragged-batch)" in titles
        assert "6. Feature: Speculative Decoding (k=3)" in titles
        assert "7. Feature: CUDA Graph" in titles
        assert any("Step Dispatch Share" in t for t in titles)
        xlabels = [ax.get_xlabel() for ax in captured_figs[-1].axes if ax.get_xlabel()]
        assert any("All-Acc: 35.0%" in xl for xl in xlabels)
        assert any("Pad Eff: 87.5%" in xl for xl in xlabels)

        # 缺失全部阶段二字段的旧版记录保持 100% 兼容（省略总吞吐列，零告警渲染）
        legacy_dict = _make_single_case_scheduler_dict(
            "v0.4.0-legacy", "kv-cache+continuous-batching", 2200.0, 45.0
        )
        del legacy_dict["cases"][0]["total_throughput_tok_s"]
        legacy_validated = validate_benchmark_record(
            legacy_dict, require_single_case=True
        )
        assert "总吞吐 (tok/s)" not in markdown_table(
            [legacy_validated], legacy_validated
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            plot_profiling_and_optimization(
                legacy_validated, tmp_path / "prof_legacy.png"
            )
        legacy_titles = [
            ax.get_title() for ax in captured_figs[-1].axes if ax.get_title()
        ]
        assert any(
            "1. Step Phase Breakdown & Wall-Time Attribution" in t for t in legacy_titles
        )
    finally:
        for fig in captured_figs:
            orig_close(fig)


def test_kv_offloading_schema_and_plotting_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """验证 KVOffloadingConfigRecord / OffloadingMetricsRecord / CaseKeyRecord 扩展字段
    通过 Pydantic 校验并与 wide_df / report / plotting 100% 兼容。"""
    import warnings

    import matplotlib.pyplot as plt

    def stat(v: float) -> dict[str, float]:
        return {"median": v, "mean": v, "std": 0.1, "min": v, "max": v}

    offload_dict = _make_single_case_scheduler_dict(
        "v0.17.0",
        "paged-kv-cache(block_size=16,prefix_caching)+continuous-batching"
        "+ragged-batch(256)+kv-offload(cpu_blocks=64)",
        1200.0,
        18.0,
    )
    case_d = offload_dict["cases"][0]
    case_d["paged_cache_config"] = {
        "block_size": 16,
        "num_blocks": 32,
        "prefix_caching": True,
    }
    case_d["kv_offloading_config"] = {
        "num_cpu_blocks": 64,
        "sync_load_max_blocks": 2,
        "eviction_policy": "lru",
    }
    case_d["offloading_metrics"] = {
        "num_cpu_blocks": 64,
        "cpu_pool_bytes": 134217728,
        "is_cpu_pinned": True,
        "transfer_backend": "cu_memcpy_batch",
        "peak_used_cpu_blocks": stat(24.0),
        "initial_offload_hit_tokens": stat(512.0),
        "offload_hit_rate": stat(0.5),
        "num_stored_blocks": stat(32.0),
        "num_loaded_blocks": stat(16.0),
        "num_sync_load_jobs": stat(2.0),
        "num_async_load_jobs": stat(4.0),
        "num_async_store_jobs": stat(8.0),
        "num_evicted_cpu_blocks": stat(0.0),
        "num_skipped_store_blocks": stat(0.0),
        "store_bytes": stat(67108864.0),
        "load_bytes": stat(33554432.0),
        "store_transfer_ms": stat(6.0),
        "load_transfer_ms": stat(3.0),
        "store_gb_per_s": stat(11.18),
        "load_gb_per_s": stat(11.18),
        "transfer_wait_ms": stat(0.5),
        "num_overlapped_steps": stat(5.0),
    }

    validated = validate_benchmark_record(offload_dict, require_single_case=True)
    assert isinstance(validated, SchedulerBenchmarkRecord)
    v_case = validated.cases[0]
    assert isinstance(v_case.kv_offloading_config, KVOffloadingConfigRecord)
    assert v_case.kv_offloading_config.num_cpu_blocks == 64
    assert v_case.kv_offloading_config.sync_load_max_blocks == 2
    assert isinstance(v_case.offloading_metrics, OffloadingMetricsRecord)
    assert v_case.offloading_metrics.transfer_backend == "cu_memcpy_batch"
    assert v_case.offloading_metrics.offload_hit_rate.median == pytest.approx(0.5)
    # 兼容缺少细粒度提交与隐藏占比字段的历史记录（缺省为 None）
    assert v_case.offloading_metrics.store_submit_ms is None
    assert v_case.offloading_metrics.load_submit_ms is None
    assert v_case.offloading_metrics.non_exposed_transfer_ms is None
    assert v_case.offloading_metrics.hidden_transfer_ratio is None

    # 携带完整细粒度提交耗时、隐藏占比与淘汰/跳过计数的新记录同样通过校验
    case_d["offloading_metrics"].update(
        {
            "num_evicted_cpu_blocks": stat(2.0),
            "num_skipped_store_blocks": stat(1.0),
            "store_submit_ms": stat(0.18),
            "load_submit_ms": stat(0.09),
            "non_exposed_transfer_ms": stat(8.5),
            "hidden_transfer_ratio": stat(8.5 / 9.0),
        }
    )
    validated_full = validate_benchmark_record(offload_dict, require_single_case=True)
    assert isinstance(validated_full, SchedulerBenchmarkRecord)
    full_om = validated_full.cases[0].offloading_metrics
    assert isinstance(full_om, OffloadingMetricsRecord)
    assert full_om.store_submit_ms is not None
    assert full_om.store_submit_ms.median == pytest.approx(0.18)
    assert full_om.load_submit_ms is not None
    assert full_om.load_submit_ms.median == pytest.approx(0.09)
    assert full_om.non_exposed_transfer_ms is not None
    assert full_om.non_exposed_transfer_ms.median == pytest.approx(8.5)
    assert full_om.hidden_transfer_ratio is not None
    assert 0.0 <= full_om.hidden_transfer_ratio.median <= 1.0

    key_rec = CaseKeyRecord(
        workload_id="w",
        caching_method="paged-kv-cache",
        batching_method="continuous-batching",
        max_running_requests=4,
        kv_offload_cpu_blocks=64,
        kv_offload_sync_load_max_blocks=2,
    )
    assert key_rec.kv_offload_cpu_blocks == 64
    assert key_rec.kv_offload_sync_load_max_blocks == 2
    legacy_key_rec = CaseKeyRecord(
        workload_id="w",
        caching_method="paged-kv-cache",
        batching_method="continuous-batching",
        max_running_requests=4,
    )
    assert legacy_key_rec.kv_offload_cpu_blocks is None
    assert legacy_key_rec.kv_offload_sync_load_max_blocks is None

    wide_df = records_to_wide_df([validated])
    assert len(wide_df) == 1
    assert "makespan_ms.median" in wide_df.columns
    assert "v0.17.0" in markdown_table([validated], validated)
    legacy_summary = generate_profiling_summary(validated)
    assert "**KV Cache Offloading（`cu_memcpy_batch`，pinned）**" in legacy_summary
    assert "`cpu offload pool` 峰值 `24/64` 块" in legacy_summary
    assert "Host Submit D2H/H2D" not in legacy_summary

    full_summary = generate_profiling_summary(validated_full)
    assert "**KV Cache Offloading（`cu_memcpy_batch`，pinned）**" in full_summary
    assert "Host Submit D2H/H2D `0.18` / `0.09 ms`" in full_summary
    assert "非暴露传输 `8.50 ms`（隐藏占比 `94.4%`）" in full_summary
    assert "LRU 淘汰 `2` 块 / 背压跳过 `1` 块" in full_summary

    captured_figs: list = []
    orig_close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: captured_figs.append(fig))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            plot_profiling_and_optimization(validated, tmp_path / "prof_offload.png")
            legacy_titles = [
                ax.get_title() for ax in captured_figs[-1].axes if ax.get_title()
            ]
            assert any(
                "Feature: KV Offloading (cu_memcpy_batch)" in t for t in legacy_titles
            )
            plot_profiling_and_optimization(
                validated_full, tmp_path / "prof_offload_full.png"
            )
            full_titles = [
                ax.get_title() for ax in captured_figs[-1].axes if ax.get_title()
            ]
            assert any(
                "Feature: KV Offloading (cu_memcpy_batch)" in t for t in full_titles
            )
    finally:
        for fig in captured_figs:
            orig_close(fig)
