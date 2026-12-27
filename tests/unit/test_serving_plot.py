"""Serving 专项可视化（bench.plotting.serving）与 `bench plot serving` CLI 单元测试。"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import pytest

from mini_infra.bench.plotting.serving import (
    compute_serving_kpis,
    extract_compare_concurrency_series,
    extract_compare_qps_series,
    extract_concurrency_series,
    extract_qps_series,
    generate_compare_concurrency_report,
    generate_compare_qps_report,
    generate_concurrency_report,
    generate_qps_report,
    plot_compare_concurrency_pareto,
    plot_compare_concurrency_scaling_and_slo,
    plot_compare_qps_interactivity_and_efficiency,
    plot_compare_qps_load_sweep_and_slo,
    plot_concurrency_pareto,
    plot_concurrency_scaling_and_slo,
    plot_qps_interactivity_and_efficiency,
    plot_qps_load_sweep_and_slo,
)
from mini_infra.cli import main


def _stat(median: float, std: float = 0.5) -> dict[str, float]:
    return {
        "median": median,
        "mean": median,
        "std": std,
        "min": max(0.0, median - std),
        "p90": median + std * 0.5,
        "p95": median + std,
        "p99": median + std * 1.5,
        "max": median + std * 2.0,
    }


def _make_case(
    *,
    workload_id: str,
    engine_config: str,
    mrr: int,
    arrival_times_ms: float | list[float],
    output_tok_s: float,
    total_tok_s: float,
    req_s: float,
    ttft: tuple[float, float, float],
    queue_p95: float,
    tpot: tuple[float, float, float],
    itl: tuple[float, float, float, float],
    e2e: tuple[float, float, float],
    attainment_rate: float | None = None,
    goodput_req_s: float | None = None,
    goodput_tok_s: float | None = None,
    slo_target: dict[str, float] | None = None,
    decode_mbu: float = 0.45,
    prefill_mfu: float = 0.35,
    gpu_busy: float = 0.96,
    peak_alloc_mb: float = 8800.0,
    peak_used_blocks: int = 32,
    num_blocks: int = 64,
) -> dict[str, Any]:
    case: dict[str, Any] = {
        "workload_id": workload_id,
        "engine_config": engine_config,
        "num_total_requests": 32,
        "prompt_len": 160,
        "max_new_tokens": 64,
        "repeats": 3,
        "warmup": 1,
        "max_running_requests": mrr,
        "arrival_times_ms": arrival_times_ms,
        "e2e_wall_ms": _stat(e2e[1]),
        "e2e_model_ms": _stat(e2e[1] * gpu_busy),
        "throughput_tok_s": _stat(output_tok_s, std=output_tok_s * 0.01),
        "total_throughput_tok_s": _stat(total_tok_s, std=total_tok_s * 0.01),
        "throughput_req_s": _stat(req_s, std=0.05),
        "gpu_time_ratio": _stat(gpu_busy, std=0.005),
        "memory": {
            "weights_mb": 7672.0,
            "baseline_allocated_mb": 7800.0,
            "peak_allocated_mb": peak_alloc_mb,
            "dynamic_peak_mb": peak_alloc_mb - 7800.0,
            "peak_reserved_mb": peak_alloc_mb + 200.0,
            "fragmentation_mb": 200.0,
            "kv_cache": {
                "peak_live_kv_cache_mb": 320.0,
                "peak_kv_cache_pool_mb": 640.0,
                "paged_cache": {
                    "block_size": 16,
                    "bytes_per_block": 1048576,
                    "num_blocks": num_blocks,
                    "peak_used_blocks": peak_used_blocks,
                    "mean_block_utilization": 0.88,
                },
            },
        },
        "packing": {
            "padding_efficiency": _stat(1.0, std=0.0),
            "slot_utilization": _stat(1.0, std=0.0),
            "running_capacity_utilization": _stat(0.85, std=0.01),
        },
        "efficiency": {
            "prefill_mfu": prefill_mfu,
            "decode_mfu": 0.04,
            "decode_mbu": decode_mbu,
        },
        "schedule": {
            "request_count": 32,
            "max_running_requests": mrr,
            "makespan_ms": _stat(e2e[2]),
            "busy_ms": _stat(e2e[2] * 0.98),
            "cache_management_ms": _stat(12.0),
            "cache_management_fraction": _stat(0.005, std=0.001),
            "queue_ms_p50": _stat(queue_p95 * 0.4),
            "queue_ms_p95": _stat(queue_p95),
            "queue_ms_p99": _stat(queue_p95 * 1.15),
            "prefill_ms_p50": _stat(ttft[0] - queue_p95 * 0.2),
            "prefill_ms_p95": _stat(ttft[1] - queue_p95 * 0.5),
            "prefill_ms_p99": _stat(ttft[2] - queue_p95 * 0.5),
            "ttft_ms_p50": _stat(ttft[0]),
            "ttft_ms_p95": _stat(ttft[1]),
            "ttft_ms_p99": _stat(ttft[2]),
            "end_to_end_ms_p50": _stat(e2e[0]),
            "end_to_end_ms_p95": _stat(e2e[1]),
            "end_to_end_ms_p99": _stat(e2e[2]),
            "decode_tpot_ms_p50": _stat(tpot[0]),
            "decode_tpot_ms_p95": _stat(tpot[1]),
            "decode_tpot_ms_p99": _stat(tpot[2]),
            "itl_ms_p50": _stat(itl[0]),
            "itl_ms_p95": _stat(itl[1]),
            "itl_ms_p99": _stat(itl[2]),
            "itl_ms_max": _stat(itl[3]),
        },
        "repeat_samples": [],
        "sample_event_trace": [],
    }
    if (
        attainment_rate is not None
        and goodput_req_s is not None
        and goodput_tok_s is not None
    ):
        case["slo_metrics"] = {
            "target": slo_target or {"ttft_ms": 1000.0, "tpot_ms": 50.0},
            "attainment_rate": _stat(attainment_rate, std=0.01),
            "goodput_req_s": _stat(goodput_req_s, std=0.05),
            "goodput_tok_s": _stat(goodput_tok_s, std=2.0),
        }
    return case


def _wrap_suite_record(
    *,
    suite_name: str,
    tag: str,
    cases: list[dict[str, Any]],
    comparisons: list[dict[str, Any]] | None = None,
    suite_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    eng_cfg = cases[0]["engine_config"]
    suite_block: dict[str, Any] = {"name": suite_name, "engine": "scheduler"}
    if suite_spec is not None:
        suite_block["spec"] = suite_spec
    return {
        "schema_version": 1,
        "engine": "scheduler",
        "tag": tag,
        "release_feature": None,
        "engine_config": eng_cfg,
        "timestamp": "2026-12-26T22:00:00+0000",
        "git": {
            "commit": "f702353",
            "branch": "main",
            "dirty": False,
            "message": "serving test",
        },
        "env": {
            "gpu": "NVIDIA L4",
            "total_memory_mb": 22528.0,
            "torch": "2.14.1+cu130",
            "cuda": "13.0",
        },
        "peak_specs": {"bandwidth_gbs": 300.0, "tflops": 121.0},
        "model": {
            "model": "Qwen/Qwen3-4B",
            "revision": "1cfa9a7208912126459214e8b04321603b3df600",
            "dtype": "torch.float16",
            "vocab_size": 151936,
            "hidden_size": 2560,
            "intermediate_size": 9728,
            "num_hidden_layers": 36,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "tie_word_embeddings": True,
        },
        "model_cost": {"n_params": 4_022_000_000, "weight_bytes": 8_044_000_000},
        "config": {"warmup": 1, "repeats": 3, "model": "Qwen/Qwen3-4B"},
        "correctness": {eng_cfg: {"checked": True, "passed": True, "match_ratio": 1.0}},
        "suite": suite_block,
        "cases": cases,
        "comparisons": comparisons or [],
    }


def _make_concurrency_pareto_record(
    *,
    tag: str = "v0.16.0",
    with_slo: bool = True,
    scale_factor: float = 1.0,
) -> dict[str, Any]:
    rows = [
        # mrr, out_tok_s, ttft(50/95/99), q95, tpot(50/95/99), att, mbu, mem_mb, blocks
        (1, 34.0, (95, 130, 150), 0.0, (28.0, 30.0, 31.5), 1.00, 0.42, 8450.0, 12),
        (2, 66.0, (130, 210, 240), 40.0, (29.5, 32.0, 34.0), 1.00, 0.55, 8620.0, 18),
        (4, 126.0, (210, 380, 440), 120.0, (31.5, 35.0, 37.5), 1.00, 0.68, 8910.0, 28),
        (8, 228.0, (360, 620, 740), 320.0, (35.0, 41.0, 44.5), 1.00, 0.77, 9420.0, 42),
        (16, 365.0, (580, 920, 1080), 620.0, (42.5, 48.5, 53.0), 0.94, 0.83, 10240.0, 56),
        (
            32,
            440.0,
            (1120, 1850, 2180),
            1420.0,
            (58.0, 68.0, 76.0),
            0.31,
            0.86,
            11800.0,
            63,
        ),
    ]
    cases: list[dict[str, Any]] = []
    for mrr, out_s, ttft, q95, tpot, att, mbu, mem_mb, used_blk in rows:
        scaled_out = out_s * scale_factor
        scaled_tpot = tuple(v / scale_factor for v in tpot)
        req_s = scaled_out / 64.0
        cases.append(
            _make_case(
                workload_id="pareto_medium_saturated",
                engine_config=(
                    f"paged-kv-cache(block_size=16)+continuous-batching+mrr={mrr}"
                    "+ragged-batch(token_budget=256)+flash-attention"
                    "+cuda-graph(full-and-piecewise)"
                ),
                mrr=mrr,
                arrival_times_ms=0.0,
                output_tok_s=scaled_out,
                total_tok_s=scaled_out * 3.4,
                req_s=req_s,
                ttft=ttft,
                queue_p95=q95,
                tpot=(scaled_tpot[0], scaled_tpot[1], scaled_tpot[2]),
                itl=(
                    scaled_tpot[0],
                    scaled_tpot[1] * 1.15,
                    scaled_tpot[2] * 1.35,
                    scaled_tpot[2] * 1.75,
                ),
                e2e=(
                    ttft[0] + 64 * scaled_tpot[0],
                    ttft[1] + 64 * scaled_tpot[1],
                    ttft[2] + 64 * scaled_tpot[2],
                ),
                attainment_rate=att if with_slo else None,
                goodput_req_s=req_s * att if with_slo else None,
                goodput_tok_s=scaled_out * att if with_slo else None,
                decode_mbu=mbu,
                prefill_mfu=0.30 + 0.03 * min(mrr, 8),
                peak_alloc_mb=mem_mb,
                peak_used_blocks=used_blk,
            )
        )
    comparisons = [
        {
            "baseline_key": {
                "workload_id": "pareto_medium_saturated",
                "caching_method": "paged-kv-cache",
                "batching_method": "continuous-batching",
                "max_running_requests": 1,
                "canonical_id": "mrr=1",
            },
            "candidate_key": {
                "workload_id": "pareto_medium_saturated",
                "caching_method": "paged-kv-cache",
                "batching_method": "continuous-batching",
                "max_running_requests": 16,
                "canonical_id": "mrr=16",
            },
            "metric_path": "slo_metrics.goodput_tok_s",
            "metric_name": "goodput",
            "kind": "gain",
            "baseline_value": 34.0,
            "candidate_value": 343.1,
            "ratio": 10.09,
            "relative_delta": 9.09,
            "formatted": "goodput +909.1%",
        }
    ]
    suite_spec: dict[str, Any] = {
        "name": "concurrency-pareto-serving",
        "system": {"scheduler_spec": {"max_running_requests": 1}},
        "sweep": {
            "system": {
                "scheduler_spec": [{"max_running_requests": mrr} for mrr, *_ in rows]
            }
        },
        "workload": {
            "id": "pareto_medium_saturated",
            "count": 32,
            "arrival_ms": 0,
        },
    }
    return _wrap_suite_record(
        suite_name="concurrency-pareto-serving",
        tag=tag,
        cases=cases,
        comparisons=comparisons,
        suite_spec=suite_spec,
    )


def _make_qps_sweep_record(
    *, tag: str = "v0.16.0", with_slo: bool = True
) -> dict[str, Any]:
    # 5 档泊松到达间隔 -> realized QPS ~ 2.5, 5.0, 10.0, 20.0, 50.0 req/s
    specs = [
        (400.0, 155.0, (140, 210, 260), 10.0, (31.0, 34.0, 37.0), 1.00),
        (200.0, 290.0, (190, 320, 410), 45.0, (35.0, 40.0, 44.0), 1.00),
        (100.0, 385.0, (340, 690, 860), 280.0, (41.0, 47.0, 51.0), 0.94),
        (50.0, 415.0, (820, 1520, 1890), 1180.0, (46.0, 54.0, 61.0), 0.44),
        (20.0, 420.0, (1650, 2940, 3450), 2620.0, (52.0, 63.0, 72.0), 0.12),
    ]
    eng_cfg = (
        "paged-kv-cache(block_size=16)+continuous-batching+mrr=16"
        "+ragged-batch(token_budget=256)+flash-attention"
        "+cuda-graph(full-and-piecewise)"
    )
    cases: list[dict[str, Any]] = []
    for interval_ms, out_s, ttft, q95, tpot, att in specs:
        arrivals = [i * interval_ms for i in range(32)]
        req_s = out_s / 64.0
        cases.append(
            _make_case(
                workload_id=f"poisson_interval_{int(interval_ms)}ms",
                engine_config=eng_cfg,
                mrr=16,
                arrival_times_ms=arrivals,
                output_tok_s=out_s,
                total_tok_s=out_s * 3.4,
                req_s=req_s,
                ttft=ttft,
                queue_p95=q95,
                tpot=tpot,
                itl=(tpot[0], tpot[1] * 1.15, tpot[2] * 1.3, tpot[2] * 1.6),
                e2e=(
                    ttft[0] + 64 * tpot[0],
                    ttft[1] + 64 * tpot[1],
                    ttft[2] + 64 * tpot[2],
                ),
                attainment_rate=att if with_slo else None,
                goodput_req_s=req_s * att if with_slo else None,
                goodput_tok_s=out_s * att if with_slo else None,
                decode_mbu=min(0.86, 0.45 + out_s / 1000.0),
                prefill_mfu=0.40,
                peak_alloc_mb=9600.0,
                peak_used_blocks=48,
            )
        )
    suite_spec: dict[str, Any] = {
        "name": "arrival-rate-slo-sweep",
        "system": {"scheduler_spec": {"max_running_requests": 16}},
        "sweep": {
            "workload": {"mean_interval_ms": [int(s[0]) for s in specs]},
        },
        "workload": {
            "vars": {"mean_interval_ms": 400},
            "id": "poisson_interval_${mean_interval_ms}ms",
            "count": 32,
            "arrival_ms": {
                "poisson": {
                    "initial_burst": 4,
                    "mean_interval_ms": "${mean_interval_ms}",
                }
            },
        },
    }
    return _wrap_suite_record(
        suite_name="arrival-rate-slo-sweep",
        tag=tag,
        cases=cases,
        suite_spec=suite_spec,
    )


def test_concurrency_single_kpis_plots_report_and_cli(tmp_path: Path):
    """验证单系列 concurrency 扫描：mrr 标记、Headline KPIs、零告警双图与 CLI。"""
    rec = _make_concurrency_pareto_record()
    series = extract_concurrency_series(rec)
    assert [p.max_running_requests for p in series.points] == [1, 2, 4, 8, 16, 32]
    assert [p.load_label for p in series.points] == [
        "mrr=1",
        "mrr=2",
        "mrr=4",
        "mrr=8",
        "mrr=16",
        "mrr=32",
    ]
    assert "mrr=1" not in series.label
    assert series.points[0].interactivity_p50 == pytest.approx(1000.0 / 28.0)

    kpis = compute_serving_kpis(series, total_vram_mb=22528.0)
    assert kpis.peak_output_tok_s == pytest.approx(440.0)
    assert kpis.peak_output_load_label == "mrr=32"
    assert kpis.best_interactivity_p50 == pytest.approx(1000.0 / 28.0)
    assert kpis.best_interactivity_load_label == "mrr=1"
    assert kpis.peak_goodput_tok_s == pytest.approx(365.0 * 0.94)
    assert kpis.peak_goodput_load_label == "mrr=16"
    assert kpis.max_load_at_90_slo == "mrr=16"
    assert kpis.max_tok_s_at_90_slo == pytest.approx(365.0)
    assert kpis.max_load_at_99_slo == "mrr=8"
    assert kpis.max_tok_s_at_99_slo == pytest.approx(228.0)
    assert kpis.peak_decode_mbu_pct == pytest.approx(86.0)
    assert kpis.peak_vram_pct == pytest.approx(100.0 * (11800.0 / 22528.0))

    rec_path = tmp_path / "conc.json"
    rec_path.write_text(json.dumps(rec), encoding="utf-8")
    out_dir = tmp_path / "conc_out"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        rc = main(
            ["bench", "plot", "serving", "concurrency", str(rec_path), "-o", str(out_dir)]
        )
    assert rc == 0
    assert (out_dir / "pareto_and_interactivity.png").stat().st_size > 1000
    assert (out_dir / "concurrency_scaling_and_slo.png").stat().st_size > 1000

    report_md = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert report_md.startswith(
        "# Qwen/Qwen3-4B — 并发扩展与 Pareto 前沿报告 "
        "(Concurrency Scaling & Pareto Frontier)"
    )
    assert "[concurrency-pareto-serving]" not in report_md
    assert "- **套件规范**：`concurrency-pareto-serving`" in report_md
    assert "Experiment Environment & Methodology" in report_md
    assert "✅ Passed (match `100.0%`)" in report_md
    assert "Headline Serving KPIs" in report_md
    assert "`mrr=16` (365.0 tok/s)" in report_md
    assert "`mrr=8` (228.0 tok/s)" in report_md
    assert "Suite Comparisons" in report_md
    assert "goodput +909.1%" in report_md


def test_qps_single_kpis_plots_report_and_cli(tmp_path: Path):
    """验证单系列 qps 压力扫描：Offered QPS 推导、专用双图、mrr 元信息与 CLI。"""
    rec = _make_qps_sweep_record()
    series = extract_qps_series(rec)
    assert [p.load_value for p in series.points] == pytest.approx(
        [2.5, 5.0, 10.0, 20.0, 50.0]
    )
    # QPS 模式保留 engine_config 中的 mrr=16
    assert "mrr=16" in series.label

    kpis = compute_serving_kpis(series, total_vram_mb=22528.0)
    assert kpis.peak_goodput_load_label == "10.0 QPS"
    assert kpis.max_load_at_90_slo == "10.0 QPS"
    assert kpis.max_load_at_99_slo == "5.0 QPS"

    rec_path = tmp_path / "qps.json"
    rec_path.write_text(json.dumps(rec), encoding="utf-8")
    out_dir = tmp_path / "qps_out"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        rc = main(["bench", "plot", "serving", "qps", str(rec_path), "-o", str(out_dir)])
    assert rc == 0
    assert (out_dir / "qps_load_sweep_and_slo.png").stat().st_size > 1000
    assert (out_dir / "qps_interactivity_and_efficiency.png").stat().st_size > 1000

    report_md = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert report_md.startswith(
        "# Qwen/Qwen3-4B — 在线到达率压测与 SLO 报告 (Online Serving Load Sweep & SLO)"
    )
    assert "[arrival-rate-slo-sweep]" not in report_md
    assert "- **套件规范**：`arrival-rate-slo-sweep`" in report_md
    assert "Offered QPS Sweep (mrr=16)" in report_md
    assert "`mrr=16`" in report_md
    assert "`10.0 QPS`" in report_md


def test_compare_concurrency_single_file_and_multi_file_cli(tmp_path: Path):
    """验证单文件多策略与多文件 compare-concurrency，均保留每点 mrr 标记。"""
    rec_a = _make_concurrency_pareto_record(tag="pareto-cmp", scale_factor=0.88)
    rec_b = _make_concurrency_pareto_record(tag="pareto-cmp", scale_factor=1.0)
    combined_cases = []
    for c in rec_a["cases"]:
        c_cp = json.loads(json.dumps(c))
        c_cp["engine_config"] = c_cp["engine_config"].replace(
            "ragged-batch(token_budget=256)", "chunked-prefill(token_budget=256)"
        )
        combined_cases.append(c_cp)
    combined_cases.extend(rec_b["cases"])
    multi_policy_rec = _wrap_suite_record(
        suite_name="chunked-prefill-vs-ragged-batch-pareto",
        tag="pareto-cmp",
        cases=combined_cases,
        suite_spec=rec_b["suite"]["spec"],
    )
    series_list = extract_compare_concurrency_series([multi_policy_rec])
    assert [s.label for s in series_list] == [
        "chunked-prefill(token_budget=256)",
        "ragged-batch(token_budget=256)",
    ]
    assert all(p.load_label.startswith("mrr=") for s in series_list for p in s.points)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        plot_compare_concurrency_pareto(
            [multi_policy_rec], tmp_path / "mp_pareto.png", percentile="p95"
        )
        plot_compare_concurrency_scaling_and_slo(
            [multi_policy_rec], tmp_path / "mp_scaling.png", percentile="p50"
        )
    mp_report = generate_compare_concurrency_report([multi_policy_rec])
    assert mp_report.startswith(
        "# Qwen/Qwen3-4B [chunked-prefill-vs-ragged-batch-pareto] — "
        "并发扩展与 Pareto 前沿多系列对比报告 (Concurrency Pareto Comparison)"
    )
    assert "`chunked-prefill(token_budget=256)`" in mp_report
    assert "`ragged-batch(token_budget=256)`" in mp_report

    # 多文件经 CLI 对比
    file_a = tmp_path / "run_a.json"
    file_b = tmp_path / "run_b.json"
    file_a.write_text(
        json.dumps(_make_concurrency_pareto_record(tag="v0.14.0", scale_factor=0.85)),
        encoding="utf-8",
    )
    file_b.write_text(
        json.dumps(_make_concurrency_pareto_record(tag="v0.16.0", scale_factor=1.05)),
        encoding="utf-8",
    )
    out_dir = tmp_path / "cli_cmp_conc"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        rc = main(
            [
                "bench",
                "plot",
                "serving",
                "compare-concurrency",
                str(file_a),
                str(file_b),
                "--labels",
                "v0.14.0 (Baseline)",
                "v0.16.0 (Optimized)",
                "--percentile",
                "p95",
                "-o",
                str(out_dir),
            ]
        )
    assert rc == 0
    assert (out_dir / "pareto_comparison.png").exists()
    assert (out_dir / "scaling_and_slo_comparison.png").exists()
    report_text = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "v0.14.0 (Baseline)" in report_text
    assert "v0.16.0 (Optimized)" in report_text


def test_compare_qps_multi_mrr_and_multi_file_cli(tmp_path: Path):
    """验证 compare-qps 在单文件多 mrr 下保留 mrr=8/16 分组，并支持多文件 CLI 叠加。"""
    rec_m8 = _make_qps_sweep_record(tag="qps-mrr")
    rec_m16 = _make_qps_sweep_record(tag="qps-mrr")
    for c in rec_m8["cases"]:
        c["max_running_requests"] = 8
        c["engine_config"] = c["engine_config"].replace("+mrr=16+", "+mrr=8+")
        c["throughput_tok_s"]["median"] *= 0.85
    combined_qps = _wrap_suite_record(
        suite_name="qps-mrr-compare",
        tag="qps-mrr",
        cases=[*rec_m8["cases"], *rec_m16["cases"]],
        suite_spec=rec_m16["suite"]["spec"],
    )
    series_list = extract_compare_qps_series([combined_qps])
    assert [s.label for s in series_list] == ["mrr=8", "mrr=16"]

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        plot_compare_qps_load_sweep_and_slo([combined_qps], tmp_path / "cq_slo.png")
        plot_compare_qps_interactivity_and_efficiency(
            [combined_qps], tmp_path / "cq_eff.png"
        )
    cq_report = generate_compare_qps_report([combined_qps])
    assert "`mrr=8`" in cq_report
    assert "`mrr=16`" in cq_report

    # 多文件经 CLI 对比
    q1 = tmp_path / "q1.json"
    q2 = tmp_path / "q2.json"
    q1.write_text(json.dumps(_make_qps_sweep_record(tag="v0.16.0")), encoding="utf-8")
    rec_v17 = _make_qps_sweep_record(tag="v0.17.0")
    for c in rec_v17["cases"]:
        c["throughput_tok_s"]["median"] *= 1.12
    q2.write_text(json.dumps(rec_v17), encoding="utf-8")
    out_dir = tmp_path / "cli_cmp_qps"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        rc = main(
            [
                "bench",
                "plot",
                "serving",
                "compare-qps",
                str(q1),
                str(q2),
                "--labels",
                "v0.16",
                "v0.17",
                "--percentile",
                "p95",
                "-o",
                str(out_dir),
            ]
        )
    assert rc == 0
    assert (out_dir / "qps_slo_comparison.png").exists()
    assert (out_dir / "qps_interactivity_and_efficiency_comparison.png").exists()
    rep = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "`v0.16`" in rep
    assert "`v0.17`" in rep
    assert "mrr=16" in rep


def test_serving_without_slo_and_error_guards(tmp_path: Path):
    """验证缺失 slo_metrics 优雅降级，以及错配命令/非法输入的显式报错。"""
    no_slo_rec = _make_concurrency_pareto_record(with_slo=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        plot_concurrency_pareto(no_slo_rec, tmp_path / "noslo_pareto.png")
        plot_concurrency_scaling_and_slo(no_slo_rec, tmp_path / "noslo_scaling.png")
    assert "未配置" in generate_concurrency_report(no_slo_rec)

    no_slo_qps = _make_qps_sweep_record(with_slo=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        plot_qps_load_sweep_and_slo(no_slo_qps, tmp_path / "noslo_qps_load.png")
        plot_qps_interactivity_and_efficiency(no_slo_qps, tmp_path / "noslo_qps_eff.png")
    assert "未配置" in generate_qps_report(no_slo_qps)

    # 单配置误传给 compare-concurrency / compare-qps 应报错
    with pytest.raises(ValueError, match="至少需要 2 条"):
        extract_compare_concurrency_series([no_slo_rec])
    with pytest.raises(ValueError, match="至少需要 2 条"):
        extract_compare_qps_series([no_slo_qps])

    # 并发饱和记录（无 sweep.workload）误传给 qps 应在 sweep 校验期拦截
    with pytest.raises(ValueError, match="sweep.workload"):
        extract_qps_series(no_slo_rec)

    # 声明了 QPS sweep 但实测 arrival_times_ms 为 0 应在点构建期拦截
    bad_arr_qps = json.loads(json.dumps(no_slo_qps))
    bad_arr_qps["cases"][0]["arrival_times_ms"] = 0.0
    with pytest.raises(ValueError, match="arrival_times_ms"):
        extract_qps_series(bad_arr_qps)

    # labels 数量错配应报错
    with pytest.raises(ValueError, match="labels 长度"):
        extract_compare_concurrency_series([no_slo_rec, no_slo_rec], labels=["only-one"])

    # Lockstep 记录误传应报错
    lockstep_path = Path("benchmarks/results/release/v0.3.0/evolution/lockstep.json")
    with pytest.raises(ValueError, match="仅支持 scheduler"):
        main(
            [
                "bench",
                "plot",
                "serving",
                "concurrency",
                str(lockstep_path),
                "-o",
                str(tmp_path),
            ]
        )


def test_scheme_a_suite_sweep_invariants_and_comparability(tmp_path: Path):
    """验证方案 A 的全部校验边界：suite.spec.sweep、实测不变量与跨文件口径一致性。"""
    from mini_infra.bench.spec.suite.loader import load_suite_spec

    conc_rec = _make_concurrency_pareto_record()
    qps_rec = _make_qps_sweep_record()

    # 1. 非 Suite JSON（缺少 suite / suite.spec，如 bench release / history）直接拦截
    no_suite = json.loads(json.dumps(conc_rec))
    no_suite["suite"] = None
    with pytest.raises(ValueError, match="suite.spec"):
        extract_concurrency_series(no_suite)
    with pytest.raises(ValueError, match="suite.spec"):
        extract_qps_series(no_suite)

    # 2. QPS JSON 错传给 concurrency / compare-concurrency 必须报错
    with pytest.raises(ValueError, match="max_running_requests"):
        extract_concurrency_series(qps_rec)
    with pytest.raises(ValueError, match="max_running_requests"):
        extract_compare_concurrency_series([qps_rec, qps_rec])

    # 3. concurrency 同时扫多档 sweep.workload 必须报错
    mixed_wl_conc = json.loads(json.dumps(conc_rec))
    mixed_wl_conc["suite"]["spec"]["sweep"]["workload"] = {"mean_interval_ms": [400, 200]}
    with pytest.raises(ValueError, match="sweep.workload"):
        extract_concurrency_series(mixed_wl_conc)

    # 4. 真实非 QPS 错峰消融套件（eager-vs-cuda-graph-serving.yaml）对两条子命令均报错
    eager_cg = load_suite_spec(
        Path("benchmarks/specs/ablation/scheduler/eager-vs-cuda-graph-serving.yaml")
    )
    eager_as_qps = json.loads(json.dumps(qps_rec))
    eager_as_qps["suite"] = eager_cg.info()
    with pytest.raises(ValueError, match="arrival_ms"):
        extract_qps_series(eager_as_qps)
    eager_as_conc = json.loads(json.dumps(conc_rec))
    eager_as_conc["suite"] = eager_cg.info()
    with pytest.raises(ValueError, match="max_running_requests"):
        extract_concurrency_series(eager_as_conc)

    # 5. QPS sweep 同时改变非到达率负载形态字段（如 prompt_len）必须报错
    shape_sweep_qps = json.loads(json.dumps(qps_rec))
    shape_sweep_qps["suite"]["spec"]["sweep"]["workload"]["prompt_len"] = [128, 512]
    shape_sweep_qps["suite"]["spec"]["workload"]["prompt_len"] = "${prompt_len}"
    with pytest.raises(ValueError, match="负载形态"):
        extract_qps_series(shape_sweep_qps)

    # 6. 真实 Serving / Pareto YAML 的 spec 通过对应校验
    real_conc = load_suite_spec(
        Path("benchmarks/specs/release/serving/concurrency-pareto-serving.yaml")
    )
    real_qps = load_suite_spec(
        Path("benchmarks/specs/release/serving/arrival-rate-slo-sweep.yaml")
    )
    conc_with_real_spec = json.loads(json.dumps(conc_rec))
    conc_with_real_spec["suite"] = real_conc.info()
    assert len(extract_concurrency_series(conc_with_real_spec).points) == 6
    qps_with_real_spec = json.loads(json.dumps(qps_rec))
    qps_with_real_spec["suite"] = real_qps.info()
    assert len(extract_qps_series(qps_with_real_spec).points) == 5

    # 7. 实测不变量：单点、重复横轴档位、同系列内负载规模变化均报错
    single_pt = json.loads(json.dumps(conc_rec))
    single_pt["cases"] = single_pt["cases"][:1]
    with pytest.raises(ValueError, match="至少需要 2 个采样点"):
        extract_concurrency_series(single_pt)

    dup_mrr = json.loads(json.dumps(conc_rec))
    dup_mrr["cases"].append(json.loads(json.dumps(dup_mrr["cases"][0])))
    with pytest.raises(ValueError, match="重复的横轴档位"):
        extract_concurrency_series(dup_mrr)

    dup_qps = json.loads(json.dumps(qps_rec))
    dup_qps["cases"].append(json.loads(json.dumps(dup_qps["cases"][0])))
    with pytest.raises(ValueError, match="重复的横轴档位"):
        extract_qps_series(dup_qps)

    inconsistent_shape = json.loads(json.dumps(conc_rec))
    inconsistent_shape["cases"][-1]["num_total_requests"] = 64
    with pytest.raises(ValueError, match="静态负载规模"):
        extract_concurrency_series(inconsistent_shape)

    # 8. compare-* 跨文件口径一致性：model / dtype / 负载规模 / SLO 目标冲突均报错
    diff_model = _make_concurrency_pareto_record(tag="v0.17.0")
    diff_model["model"]["model"] = "Qwen/Qwen3-8B"
    with pytest.raises(ValueError, match="相同模型"):
        extract_compare_concurrency_series([conc_rec, diff_model])

    diff_dtype = _make_concurrency_pareto_record(tag="v0.17.0")
    diff_dtype["model"]["dtype"] = "torch.bfloat16"
    with pytest.raises(ValueError, match="相同 dtype"):
        extract_compare_concurrency_series([conc_rec, diff_dtype])

    diff_wl = _make_concurrency_pareto_record(tag="v0.17.0")
    for c in diff_wl["cases"]:
        c["prompt_len"] = 512
    with pytest.raises(ValueError, match="静态负载规模"):
        extract_compare_concurrency_series([conc_rec, diff_wl])

    diff_slo = _make_qps_sweep_record(tag="v0.17.0")
    for c in diff_slo["cases"]:
        c["slo_metrics"]["target"]["ttft_ms"] = 500.0
    with pytest.raises(ValueError, match="slo_metrics.target"):
        extract_compare_qps_series([qps_rec, diff_slo])

    # 9. 跨 GPU 对比（如 L4 vs A100）合法放行，且报告/图副标题显式展示多卡
    a100_rec = _make_concurrency_pareto_record(tag="a100", scale_factor=1.6)
    a100_rec["env"]["gpu"] = "NVIDIA A100"
    a100_rec["env"]["total_memory_mb"] = 81920.0
    series_cross_gpu = extract_compare_concurrency_series([conc_rec, a100_rec])
    assert len(series_cross_gpu) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        plot_compare_concurrency_pareto(
            [conc_rec, a100_rec], tmp_path / "cross_gpu_pareto.png"
        )
    cross_md = generate_compare_concurrency_report([conc_rec, a100_rec])
    assert "NVIDIA L4 (22.0 GiB) vs NVIDIA A100 (80.0 GiB)" in cross_md


def test_serving_cli_release_mode_and_mirrored_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """验证 plot serving 的 --release 主路径、自动最新发版寻址、跨版本对比与
    results/->reports/ 自动镜像输出。"""
    from mini_infra.cli.commands.bench import plot

    results_root = tmp_path / "results"
    reports_root = tmp_path / "reports"
    release_results = results_root / "release"
    release_reports = reports_root / "release"
    monkeypatch.setattr(plot, "RESULTS_DIR", results_root)
    monkeypatch.setattr(plot, "REPORTS_DIR", reports_root)
    monkeypatch.setattr(plot, "RELEASE_RESULTS_DIR", release_results)
    monkeypatch.setattr(plot, "RELEASE_REPORTS_DIR", release_reports)

    # 准备 v0.16.0 与 v0.17.0 两份 release serving 结果
    v16_conc = _make_concurrency_pareto_record(tag="v0.16.0", scale_factor=0.92)
    v16_conc["timestamp"] = "2026-12-26T20:00:00+0000"
    v17_conc = _make_concurrency_pareto_record(tag="v0.17.0", scale_factor=1.10)
    v17_conc["timestamp"] = "2026-12-27T20:00:00+0000"
    v17_qps = _make_qps_sweep_record(tag="v0.17.0")
    v17_qps["timestamp"] = "2026-12-27T20:05:00+0000"

    v16_conc_path = (
        release_results / "v0.16.0" / "serving" / "concurrency-pareto-serving.json"
    )
    v17_conc_path = (
        release_results / "v0.17.0" / "serving" / "concurrency-pareto-serving.json"
    )
    v17_qps_path = release_results / "v0.17.0" / "serving" / "arrival-rate-slo-sweep.json"
    for path, payload in (
        (v16_conc_path, v16_conc),
        (v17_conc_path, v17_conc),
        (v17_qps_path, v17_qps),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    # 1. --release v0.16.0 自动镜像输出至 reports/release/v0.16.0/serving/<suite>/
    #    并自动刷新 reports/release/v0.16.0/SUMMARY.md
    assert main(["bench", "plot", "serving", "concurrency", "--release", "v0.16.0"]) == 0
    v16_report_dir = (
        release_reports / "v0.16.0" / "serving" / "concurrency-pareto-serving"
    )
    assert (v16_report_dir / "REPORT.md").exists()
    assert (v16_report_dir / "pareto_and_interactivity.png").exists()
    assert (v16_report_dir / "concurrency_scaling_and_slo.png").exists()
    assert not (v16_conc_path.parent / "REPORT.md").exists()
    v16_summary = (release_reports / "v0.16.0" / "SUMMARY.md").read_text(encoding="utf-8")
    assert (
        "./serving/concurrency-pareto-serving/pareto_and_interactivity.png" in v16_summary
    )
    assert (
        "./serving/concurrency-pareto-serving/concurrency_scaling_and_slo.png"
        not in v16_summary
    )
    assert "./serving/concurrency-pareto-serving/REPORT.md" in v16_summary

    # 2. 不传路径与 --release 时自动选取最新 release (v0.17.0) 并刷新 v0.17.0/SUMMARY.md
    assert main(["bench", "plot", "serving", "qps"]) == 0
    v17_qps_report_dir = (
        release_reports / "v0.17.0" / "serving" / "arrival-rate-slo-sweep"
    )
    assert (v17_qps_report_dir / "REPORT.md").exists()
    assert (v17_qps_report_dir / "qps_load_sweep_and_slo.png").exists()
    assert (v17_qps_report_dir / "qps_interactivity_and_efficiency.png").exists()
    v17_summary = (release_reports / "v0.17.0" / "SUMMARY.md").read_text(encoding="utf-8")
    assert "./serving/arrival-rate-slo-sweep/qps_load_sweep_and_slo.png" in v17_summary
    assert (
        "./serving/arrival-rate-slo-sweep/qps_interactivity_and_efficiency.png"
        not in v17_summary
    )

    # 3. 跨版本 compare-concurrency --release v0.16.0 v0.17.0
    assert (
        main(
            [
                "bench",
                "plot",
                "serving",
                "compare-concurrency",
                "--release",
                "v0.16.0",
                "v0.17.0",
            ]
        )
        == 0
    )
    cmp_dir = (
        release_reports / "comparisons" / "concurrency-pareto-serving_v0.16.0_vs_v0.17.0"
    )
    cmp_md = (cmp_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "v0.16.0" in cmp_md and "v0.17.0" in cmp_md
    assert (cmp_dir / "pareto_comparison.png").exists()

    # 4. results/ablation/ 下的单文件多策略 JSON 自动镜像输出至 reports/ablation/
    rec_a = _make_concurrency_pareto_record(tag="dev", scale_factor=0.88)
    rec_b = _make_concurrency_pareto_record(tag="dev", scale_factor=1.08)
    for c in rec_a["cases"]:
        c["engine_config"] = (
            "paged-kv-cache(block_size=16)+continuous-batching"
            f"+mrr={c['max_running_requests']}+chunked-prefill(token_budget=256)"
        )
    for c in rec_b["cases"]:
        c["engine_config"] = (
            "paged-kv-cache(block_size=16)+continuous-batching"
            f"+mrr={c['max_running_requests']}+ragged-batch(token_budget=256)"
        )
    ablation_json = (
        results_root
        / "ablation"
        / "scheduler"
        / "chunked-prefill-vs-ragged-batch-pareto"
        / "abc1234_dev.json"
    )
    ablation_json.parent.mkdir(parents=True, exist_ok=True)
    ablation_json.write_text(
        json.dumps({**rec_a, "cases": [*rec_a["cases"], *rec_b["cases"]]}),
        encoding="utf-8",
    )
    assert (
        main(["bench", "plot", "serving", "compare-concurrency", str(ablation_json)]) == 0
    )
    ablation_report_dir = (
        reports_root / "ablation" / "scheduler" / "chunked-prefill-vs-ragged-batch-pareto"
    )
    assert (ablation_report_dir / "REPORT.md").exists()
    assert not (ablation_json.parent / "REPORT.md").exists()

    # 5. 非法参数组合防护
    with pytest.raises(ValueError, match="不能同时指定"):
        main(
            [
                "bench",
                "plot",
                "serving",
                "concurrency",
                str(v16_conc_path),
                "--release",
                "v0.16.0",
            ]
        )
    with pytest.raises(ValueError, match="至少需要指定 2 个版本号"):
        main(["bench", "plot", "serving", "compare-qps", "--release", "v0.17.0"])
    with pytest.raises(FileNotFoundError, match="v9.9.9"):
        main(["bench", "plot", "serving", "qps", "--release", "v9.9.9"])


def test_release_self_contained_summary_aggregates_evolution_profiling_and_serving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """验证 bench plot history 截断截至目标版本的演进，并与 plot serving 协同自动汇总
    同一版本的完整 SUMMARY.md（含 evolution / profiling / serving 全部图片）。"""
    import shutil

    from mini_infra.cli.commands.bench import plot

    results_root = tmp_path / "results"
    reports_root = tmp_path / "reports"
    release_results = results_root / "release"
    release_reports = reports_root / "release"
    monkeypatch.setattr(plot, "RESULTS_DIR", results_root)
    monkeypatch.setattr(plot, "REPORTS_DIR", reports_root)
    monkeypatch.setattr(plot, "RELEASE_RESULTS_DIR", release_results)
    monkeypatch.setattr(plot, "RELEASE_REPORTS_DIR", release_reports)

    # 复制 3 个真实 scheduler 演进版本（baseline -> v0.4.0 -> v0.5.0）
    real_rel = Path("benchmarks/results/release")
    for ver in ("baseline", "v0.4.0", "v0.5.0"):
        dst = release_results / ver / "evolution" / "scheduler.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(real_rel / ver / "evolution" / "scheduler.json", dst)

    # 为 v0.4.0 补充两份 serving 扫描结果
    conc_path = release_results / "v0.4.0" / "serving" / "concurrency-pareto-serving.json"
    qps_path = release_results / "v0.4.0" / "serving" / "arrival-rate-slo-sweep.json"
    conc_path.parent.mkdir(parents=True, exist_ok=True)
    conc_path.write_text(
        json.dumps(_make_concurrency_pareto_record(tag="v0.4.0")), encoding="utf-8"
    )
    qps_path.write_text(
        json.dumps(_make_qps_sweep_record(tag="v0.4.0")), encoding="utf-8"
    )

    # 1. plot history --target v0.4.0：只包含截至 v0.4.0 的演进（不得混入 v0.5.0）
    assert (
        main(["bench", "plot", "history", "--engine", "scheduler", "--target", "v0.4.0"])
        == 0
    )
    assert (
        release_reports
        / "v0.4.0"
        / "evolution"
        / "scheduler"
        / "evolution_and_scaling.png"
    ).exists()
    assert (
        release_reports
        / "v0.4.0"
        / "profiling"
        / "scheduler"
        / "profiling_and_optimization.png"
    ).exists()

    # 2. 依次运行两套 plot serving --release v0.4.0，自动刷新同一份 v0.4.0/SUMMARY.md
    assert main(["bench", "plot", "serving", "concurrency", "--release", "v0.4.0"]) == 0
    assert main(["bench", "plot", "serving", "qps", "--release", "v0.4.0"]) == 0

    summary_md = (release_reports / "v0.4.0" / "SUMMARY.md").read_text(encoding="utf-8")
    assert "v0.4.0" in summary_md
    assert "v0.5.0" not in summary_md
    assert "./evolution/scheduler/evolution_and_scaling.png" in summary_md
    assert "./profiling/scheduler/profiling_and_optimization.png" in summary_md
    assert (
        "./serving/concurrency-pareto-serving/pareto_and_interactivity.png" in summary_md
    )
    assert (
        "./serving/concurrency-pareto-serving/concurrency_scaling_and_slo.png"
        not in summary_md
    )
    assert "./serving/concurrency-pareto-serving/REPORT.md" in summary_md
    assert "./serving/arrival-rate-slo-sweep/qps_load_sweep_and_slo.png" in summary_md
    assert (
        "./serving/arrival-rate-slo-sweep/qps_interactivity_and_efficiency.png"
        not in summary_md
    )
    assert "./serving/arrival-rate-slo-sweep/REPORT.md" in summary_md
    # 严格遵守「先黑盒（Evolution -> Serving）、后白盒（白盒执行剖析）」章节顺序
    evo_pos = summary_md.index("## 一、跨版本演化与扩展趋势")
    serving_pos = summary_md.index("## 二、在线服务压力扫描摘要")
    whitebox_pos = summary_md.index("## 三、白盒执行剖析摘要")
    assert evo_pos < serving_pos < whitebox_pos

    # 展示层采用正式场景名与负载模型，并按 Concurrency -> QPS 确定性排序，
    # 同时保留套件规范标识以便复现追溯
    assert "| 评测场景 | 负载模型 |" in summary_md
    assert "| 并发扩展与 Pareto 前沿 | Closed-Loop (mrr) |" in summary_md
    assert "| 在线到达率压测与 SLO | Open-Loop (Poisson QPS) |" in summary_md
    assert "### `concurrency-pareto-serving`" not in summary_md
    assert "### `arrival-rate-slo-sweep`" not in summary_md
    conc_heading_pos = summary_md.index(
        "### 1. 并发扩展与 Pareto 前沿 (Concurrency Scaling & Pareto Frontier)"
    )
    qps_heading_pos = summary_md.index(
        "### 2. 在线到达率压测与 SLO (Online Serving Load Sweep & SLO)"
    )
    assert conc_heading_pos < qps_heading_pos
    assert "套件规范：`concurrency-pareto-serving`" in summary_md
    assert "套件规范：`arrival-rate-slo-sweep`" in summary_md


def test_single_latency_panel_prefixes_legend_and_splits_itl_to_secondary_axis():
    """验证单系列延迟子图图例显式携带指标前缀，且 ITL 叠加使用独立右轴不压缩 TPOT
    刻度。"""
    from dataclasses import replace

    from mini_infra.bench.plotting._style import import_pyplot
    from mini_infra.bench.plotting.serving._common import plot_single_latency_panel

    plt = import_pyplot()
    series = extract_qps_series(_make_qps_sweep_record())
    # 构造远高于 TPOT（<= 72 ms）的 ITL P99（300 ms），检验左右双轴独立缩放
    stretched_series = replace(
        series,
        points=tuple(replace(p, itl_p99=300.0) for p in series.points),
    )

    fig, (ax_ttft, ax_tpot) = plt.subplots(1, 2)
    try:
        plot_single_latency_panel(
            ax_ttft,
            stretched_series,
            x_getter="load_value",
            metric_prefix="ttft",
            slo_threshold=1000.0,
            slo_label="SLO TTFT <= 1000 ms",
            queue_overlay=True,
        )
        ttft_labels = [t.get_text() for t in ax_ttft.get_legend().get_texts()]
        assert ttft_labels == [
            "TTFT P50",
            "TTFT P95",
            "TTFT P99",
            "Queue P95",
            "SLO TTFT <= 1000 ms",
        ]

        plot_single_latency_panel(
            ax_tpot,
            stretched_series,
            x_getter="load_value",
            metric_prefix="tpot",
            slo_threshold=50.0,
            slo_label="SLO TPOT <= 50 ms",
            itl_overlay=True,
        )
        tpot_labels = [t.get_text() for t in ax_tpot.get_legend().get_texts()]
        assert tpot_labels == [
            "TPOT P50",
            "TPOT P95",
            "TPOT P99",
            "SLO TPOT <= 50 ms",
            "ITL P99 (ms)",
        ]
        # 应创建独立的右轴承载 ITL（ms），且左轴 TPOT 上限不被 300 ms ITL 拉伸
        assert len(fig.axes) == 3
        ax_itl = fig.axes[-1]
        assert ax_itl.get_ylabel() == "ITL (ms)"
        _, tpot_top = ax_tpot.get_ylim()
        _, itl_top = ax_itl.get_ylim()
        assert tpot_top < 140.0
        assert itl_top > 350.0
    finally:
        plt.close(fig)

    # itl_p99 缺失时右轴回退为 ITL P95 (ms)
    no_p99_series = replace(
        series,
        points=tuple(replace(p, itl_p99=None) for p in series.points),
    )
    fig2, ax2 = plt.subplots(1, 1)
    try:
        plot_single_latency_panel(
            ax2,
            no_p99_series,
            x_getter="load_value",
            metric_prefix="tpot",
            itl_overlay=True,
        )
        labels2 = [t.get_text() for t in ax2.get_legend().get_texts()]
        assert "ITL P95 (ms)" in labels2
        assert "TPOT P50" in labels2
    finally:
        plt.close(fig2)
