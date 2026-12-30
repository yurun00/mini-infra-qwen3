"""bench 共享基础设施子模块（paths / stats / efficiency / env / correctness / cases）的单
元测试（CPU 可运行）。"""

import sys

import pytest

from mini_infra.bench.cases import DEFAULT_REPEATS, DEFAULT_WARMUP
from mini_infra.bench.correctness import CorrectnessReport
from mini_infra.bench.efficiency import (
    EfficiencyMetrics,
    HardwarePeakSpecs,
    ModelCostProfile,
)
from mini_infra.bench.format import format_lengths
from mini_infra.cli.commands.bench.args import add_common_args
from mini_infra.utils import percentile


@pytest.mark.parametrize(
    ("gpu_name", "expected_bandwidth", "expected_tflops"),
    [
        ("NVIDIA A100-SXM4-80GB", 1555.0, 312.0),  # 不能误命中 A10
        ("NVIDIA A10G", 600.0, 125.0),
        ("NVIDIA A10", 600.0, 125.0),
        ("NVIDIA L40S", 864.0, 362.0),  # 不能误命中 L4
        ("NVIDIA L4", 300.0, 121.0),
        ("Tesla T4", 320.0, 65.0),
        ("NVIDIA H100 80GB HBM3", 3350.0, 989.0),
        ("NVIDIA GeForce RTX 4090", 1008.0, 165.0),
    ],
)
def test_lookup_gpu_peak_specs_matches_exact_model(
    gpu_name, expected_bandwidth, expected_tflops
):
    peaks = HardwarePeakSpecs.lookup(gpu_name)
    assert peaks == HardwarePeakSpecs(
        bandwidth_gbs=expected_bandwidth, tflops=expected_tflops
    )
    assert peaks.to_dict() == {
        "bandwidth_gbs": expected_bandwidth,
        "tflops": expected_tflops,
    }


def test_lookup_gpu_peak_specs_unknown_gpu_and_overrides():
    assert HardwarePeakSpecs.lookup("Unknown GPU") == HardwarePeakSpecs(
        bandwidth_gbs=None, tflops=None
    )
    assert HardwarePeakSpecs.lookup(
        "Unknown GPU", bandwidth_gbs=100.0, tflops=10.0
    ) == HardwarePeakSpecs(
        bandwidth_gbs=100.0,
        tflops=10.0,
    )


def test_format_lengths_scalar_and_sequence():
    assert format_lengths(128) == "128"
    assert format_lengths((16, 32, 64)) == "16/32/64"
    assert format_lengths([8, 16]) == "8/16"


def test_percentile_supports_float_percent_and_matches_nearest_rank():
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 50) == 2.0
    assert percentile(values, 95) == 4.0
    assert percentile(values, 99.5) == 4.0
    assert percentile([], 50) == 0.0


def test_add_common_args_includes_warmup_and_repeats():
    import argparse

    parser = argparse.ArgumentParser()
    add_common_args(parser)
    default_args = parser.parse_args(["--tag", "test"])
    assert default_args.warmup == DEFAULT_WARMUP == 3
    assert default_args.repeats == DEFAULT_REPEATS == 10

    args = parser.parse_args(["--tag", "test", "--warmup", "2", "--repeats", "5"])
    assert args.tag == "test"
    assert args.warmup == 2
    assert args.repeats == 5


def test_repo_root_anchored_to_project_root(tmp_path):
    from mini_infra.bench.paths import (
        ABLATION_REPORTS_DIR,
        ABLATION_RESULTS_DIR,
        BENCH_ARTIFACTS_DIR,
        RELEASE_REPORTS_DIR,
        RELEASE_RESULTS_DIR,
        REPO_ROOT,
        REPORTS_DIR,
        RESULTS_DIR,
        mirror_result_to_report_dir,
        release_evolution_figure_path,
        release_evolution_result_path,
        release_profiling_figure_path,
        release_report_dir,
        release_serving_compare_report_dir,
        release_serving_report_dir,
        release_serving_result_path,
        release_summary_path,
    )

    assert REPO_ROOT.is_dir()
    assert (REPO_ROOT / "pyproject.toml").exists()
    assert BENCH_ARTIFACTS_DIR == (REPO_ROOT / "benchmarks").resolve()
    assert RESULTS_DIR == BENCH_ARTIFACTS_DIR / "results"
    assert REPORTS_DIR == BENCH_ARTIFACTS_DIR / "reports"
    assert ABLATION_RESULTS_DIR == RESULTS_DIR / "ablation"
    assert RELEASE_RESULTS_DIR == RESULTS_DIR / "release"
    assert ABLATION_REPORTS_DIR == REPORTS_DIR / "ablation"
    assert RELEASE_REPORTS_DIR == REPORTS_DIR / "release"
    assert (
        release_evolution_result_path("v0.16.0", "scheduler")
        == RELEASE_RESULTS_DIR / "v0.16.0" / "evolution" / "scheduler.json"
    )
    assert (
        release_serving_result_path("v0.16.0", "concurrency-pareto-serving")
        == RELEASE_RESULTS_DIR / "v0.16.0" / "serving" / "concurrency-pareto-serving.json"
    )
    assert release_report_dir("v0.16.0") == RELEASE_REPORTS_DIR / "v0.16.0"
    assert (
        release_summary_path("v0.16.0") == RELEASE_REPORTS_DIR / "v0.16.0" / "SUMMARY.md"
    )
    assert (
        release_evolution_figure_path("v0.16.0", "scheduler")
        == RELEASE_REPORTS_DIR
        / "v0.16.0"
        / "evolution"
        / "scheduler"
        / "evolution_and_scaling.png"
    )
    assert (
        release_profiling_figure_path("v0.16.0", "scheduler")
        == RELEASE_REPORTS_DIR
        / "v0.16.0"
        / "profiling"
        / "scheduler"
        / "profiling_and_optimization.png"
    )
    assert (
        release_serving_report_dir("v0.16.0", "arrival-rate-slo-sweep")
        == RELEASE_REPORTS_DIR / "v0.16.0" / "serving" / "arrival-rate-slo-sweep"
    )
    assert (
        release_serving_compare_report_dir(
            "concurrency-pareto-serving", ["v0.15.0", "v0.16.0"]
        )
        == RELEASE_REPORTS_DIR
        / "comparisons"
        / "concurrency-pareto-serving_v0.15.0_vs_v0.16.0"
    )
    assert (
        mirror_result_to_report_dir(
            RELEASE_RESULTS_DIR
            / "v0.16.0"
            / "serving"
            / "concurrency-pareto-serving.json"
        )
        == RELEASE_REPORTS_DIR / "v0.16.0" / "serving" / "concurrency-pareto-serving"
    )
    assert (
        mirror_result_to_report_dir(
            ABLATION_RESULTS_DIR
            / "scheduler"
            / "chunked-prefill-vs-ragged-batch-pareto"
            / "abc_dev.json"
        )
        == ABLATION_REPORTS_DIR / "scheduler" / "chunked-prefill-vs-ragged-batch-pareto"
    )
    assert mirror_result_to_report_dir(tmp_path / "external.json") is None


def test_dataclasses_attributes_and_to_dict():
    # 1. HardwarePeakSpecs
    peaks = HardwarePeakSpecs(bandwidth_gbs=864.0, tflops=362.0)
    assert peaks.bandwidth_gbs == 864.0
    assert peaks.tflops == 362.0
    assert peaks.to_dict() == {"bandwidth_gbs": 864.0, "tflops": 362.0}
    with pytest.raises(TypeError):
        _ = peaks["bandwidth_gbs"]  # type: ignore[index]

    # 2. ModelCostProfile
    cost = ModelCostProfile(
        n_params=600_000_000,
        weight_bytes=1_200_000_000,
        kv_bytes_per_token=2048,
        attn_flop_coeff=16,
    )
    assert cost.n_params == 600_000_000
    assert cost.to_dict()["kv_bytes_per_token"] == 2048
    with pytest.raises(TypeError):
        _ = cost["n_params"]  # type: ignore[index]

    # 3. EfficiencyMetrics
    eff = EfficiencyMetrics(prefill_mfu=0.45, decode_mfu=0.32, decode_mbu=0.78)
    assert eff.prefill_mfu == 0.45
    assert eff.decode_mbu == 0.78
    assert eff.to_dict()["decode_mfu"] == 0.32
    with pytest.raises(TypeError):
        _ = eff["decode_mbu"]  # type: ignore[index]

    # 4. CorrectnessReport
    rep = CorrectnessReport(
        checked=True, passed=True, match_ratio=1.0, updated_golden=False
    )
    assert rep.checked is True
    assert rep.passed is True
    assert rep.to_dict() == {
        "checked": True,
        "passed": True,
        "match_ratio": 1.0,
        "updated_golden": False,
    }
    with pytest.raises(TypeError):
        _ = rep["passed"]  # type: ignore[index]


def test_shared_modules_strictly_decoupled_from_engines():
    import mini_infra.bench.correctness as bench_correctness
    import mini_infra.bench.efficiency as bench_efficiency
    import mini_infra.bench.env as bench_env
    import mini_infra.bench.paths as bench_paths
    import mini_infra.bench.result.schema as bench_result_schema
    import mini_infra.bench.slo as bench_slo
    import mini_infra.bench.stats as bench_stats
    from mini_infra.bench.lockstep import (
        LockstepCaseResult,
        format_table,
    )
    from mini_infra.bench.result import (
        build_benchmark_record,
        save_benchmark_record,
    )

    # 0. 旧上帝模块 bench.common 已彻底删除
    assert "mini_infra.bench.common" not in sys.modules

    # 1. 各共享基础设施模块不直接反向引入引擎结果类或表格展示钩子
    for mod in (
        bench_paths,
        bench_stats,
        bench_slo,
        bench_efficiency,
        bench_env,
        bench_correctness,
        bench_result_schema,
    ):
        assert "LockstepCaseResult" not in mod.__dict__
        assert "SchedulerCaseResult" not in mod.__dict__
        assert not hasattr(mod, "format_table")
        assert not hasattr(mod, "build_benchmark_record")
        assert not hasattr(mod, "add_common_args")

    # 2. paths、stats、slo 与 result.schema 完全不依赖 torch
    assert "torch" not in bench_paths.__dict__
    assert "torch" not in bench_stats.__dict__
    assert "torch" not in bench_slo.__dict__
    assert "torch" not in bench_result_schema.__dict__

    # 3. 批处理展示与记录构建/保存在各自权威模块完整导出且可用
    assert callable(format_table)
    assert callable(getattr(LockstepCaseResult, "format_summary", None))
    assert callable(build_benchmark_record)
    assert callable(save_benchmark_record)


def test_check_correctness_flash_gates(tmp_path, monkeypatch):
    import json
    from dataclasses import replace
    from types import SimpleNamespace

    import torch

    import mini_infra.bench.correctness as correctness_mod
    from mini_infra.config import EngineConfig
    from mini_infra.core import SequenceOutput
    from mini_infra.model import DEFAULT_MODEL_ID, ModelConfig, Qwen3Config

    golden_path = tmp_path / "golden.json"
    golden_path.write_text(
        json.dumps(
            {
                "prompt": "p",
                "max_output_tokens": 3,
                "entries": {
                    DEFAULT_MODEL_ID: {
                        "bfloat16": {"tokens": [10, 20, 30], "commit": "abc"},
                        "float32": {"tokens": [10, 20, 30], "commit": "abc"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(correctness_mod, "GOLDEN_OUTPUT_PATH", golden_path)

    fake_tokenizer = SimpleNamespace(encode_chat_prompt=lambda _p: [1, 2, 3])
    logits_by_backend = {
        "eager": torch.tensor([1.0, 5.0, 2.0]),
        "flash": torch.tensor([1.2, 4.75, 2.1]),
    }

    def fake_generate(
        config,
        _model_config,
        _device,
        _prompts,
        _max_new_tokens,
        options=None,
    ):
        should_capture = bool(options and options.logits_capture != "none")
        return SimpleNamespace(
            sequences=[SequenceOutput(0, [10, 20, 99], 3, 3, "max_tokens")],
            padded_output_tokens=lambda _idx: torch.tensor([10, 20, 99]),
            first_token_logits=(
                (logits_by_backend[config.attention_backend],) if should_capture else None
            ),
        )

    monkeypatch.setattr(correctness_mod, "generate", fake_generate)

    flash_cfg = EngineConfig(attention_backend="flash")
    dummy_arch = Qwen3Config(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype="bfloat16",
        tie_word_embeddings=True,
    )
    bf16_cfg = ModelConfig(DEFAULT_MODEL_ID, arch_config=dummy_arch, dtype="bfloat16")
    fp32_arch = replace(dummy_arch, torch_dtype="float32")
    fp32_cfg = ModelConfig(DEFAULT_MODEL_ID, arch_config=fp32_arch, dtype="float32")

    with pytest.raises(ValueError, match="eager attention backend"):
        correctness_mod.check_correctness(
            bf16_cfg, fake_tokenizer, flash_cfg, torch.device("cpu"), update_golden=True
        )

    # bfloat16 + flash：首 Token 一致且首步 Logits 误差 <= 1.0 时通过
    rep_ok = correctness_mod.check_correctness(
        bf16_cfg, fake_tokenizer, flash_cfg, torch.device("cpu")
    )
    assert rep_ok.passed is True
    assert rep_ok.match_ratio == pytest.approx(2 / 3)

    # float32 下严格要求 Greedy Token 100% 一致
    rep_fp32 = correctness_mod.check_correctness(
        fp32_cfg, fake_tokenizer, flash_cfg, torch.device("cpu")
    )
    assert rep_fp32.passed is False

    # bfloat16 下若首步 Logits 误差超阈值则拒绝通过
    logits_by_backend["flash"] = torch.tensor([1.0, 8.0, 2.0])
    rep_bad = correctness_mod.check_correctness(
        bf16_cfg, fake_tokenizer, flash_cfg, torch.device("cpu")
    )
    assert rep_bad.passed is False


def test_efficiency_compute_for_schedule_prefix_cache_mixed_and_speculative():
    """验证 EfficiencyMetrics.compute_for_schedule：
    1. Prefill MFU 扣除 prefix cache 命中 FLOPs 并按比例归因 MIXED 步 Target 耗时；
    2. Decode MBU / MFU 剥离 Speculative Draft 耗时（仅计纯 DECODE 步 Target 模型耗时）；
    3. 多轮 repeats 取中位数；未知硬件峰值安全返回 None。
    """
    from mini_infra.config import BatchingMethod
    from mini_infra.core import (
        Request,
        RequestState,
        RequestStatus,
        SchedulePhase,
    )
    from mini_infra.engine.metrics import ScheduleEvent, summarize_schedule

    cost = ModelCostProfile(
        n_params=1_000_000_000,
        weight_bytes=2_000_000_000,
        kv_bytes_per_token=100_000,
        attn_flop_coeff=100_000,
    )
    peaks = HardwarePeakSpecs(bandwidth_gbs=1000.0, tflops=100.0)

    def _make_run(target_decode_ms: float, draft_decode_ms: float):
        # req0: prompt=100, hit=0; req1: prompt=100, hit=40 (computed=60)
        s0 = RequestState(
            request=Request(request_idx=0, token_ids=tuple(range(100)), max_new_tokens=3),
            status=RequestStatus.FINISHED,
            admitted_ms=0.0,
            first_token_ms=10.0,
            completion_ms=20.0,
            token_times_ms=[10.0, 15.0, 20.0],
            finish_reason="max_tokens",
        )
        s0.all_token_ids.extend([1, 2, 3])
        s1 = RequestState(
            request=Request(request_idx=1, token_ids=tuple(range(100)), max_new_tokens=2),
            status=RequestStatus.FINISHED,
            admitted_ms=10.0,
            first_token_ms=16.0,
            completion_ms=20.0,
            token_times_ms=[16.0, 20.0],
            initial_prefix_cache_hit_tokens=40,
            finish_reason="max_tokens",
        )
        s1.all_token_ids.extend([4, 5])

        events = [
            ScheduleEvent(
                phase=SchedulePhase.PREFILL,
                admitted_request_ids=(0,),
                finished_request_ids=(),
                physical_batch_size=1,
                num_scheduled_requests=1,
                num_active_requests=1,
                num_generated_tokens=1,
                num_scheduled_tokens=100,
                step_ms=10.0,
                model_ms=10.0,
                cache_management_ms=0.0,
                scheduler_ms=0.0,
                live_kv_cache_bytes=0,
                num_prefill_tokens=100,
            ),
            # MIXED 步：60 prefill tokens + 4 decode tokens = 64 total, target_ms=8.0
            # => prefill 归因耗时 = 8.0 * (60 / 64) = 7.5 ms
            ScheduleEvent(
                phase=SchedulePhase.MIXED,
                admitted_request_ids=(1,),
                finished_request_ids=(),
                physical_batch_size=2,
                num_scheduled_requests=2,
                num_active_requests=2,
                num_generated_tokens=2,
                num_scheduled_tokens=64,
                step_ms=10.0,
                model_ms=10.0,
                cache_management_ms=0.0,
                scheduler_ms=0.0,
                live_kv_cache_bytes=0,
                num_prefill_tokens=60,
                draft_model_ms=2.0,
            ),
            # 纯 DECODE / Verify 步：2 reqs，共 6 scheduled tokens，accessed_kv=200
            ScheduleEvent(
                phase=SchedulePhase.DECODE,
                admitted_request_ids=(),
                finished_request_ids=(0, 1),
                physical_batch_size=2,
                num_scheduled_requests=2,
                num_active_requests=2,
                num_generated_tokens=4,
                num_scheduled_tokens=6,
                step_ms=target_decode_ms + draft_decode_ms,
                model_ms=target_decode_ms + draft_decode_ms,
                cache_management_ms=0.0,
                scheduler_ms=0.0,
                live_kv_cache_bytes=0,
                accessed_kv_cache_tokens=200,
                draft_model_ms=draft_decode_ms,
            ),
        ]
        return summarize_schedule(
            BatchingMethod.CONTINUOUS, [s0, s1], events, 2, 0.0, 0.0
        )

    # 3 轮 Target Decode 耗时分别为 4 / 5 / 10 ms，即使 Draft 耗时变化也不污染 Target MBU
    runs = [_make_run(4.0, 3.0), _make_run(5.0, 12.0), _make_run(10.0, 1.0)]
    eff = EfficiencyMetrics.compute_for_schedule(cost, peaks, runs)

    expected_prefill_flops = (
        2 * cost.n_params * 100
        + 2 * cost.attn_flop_coeff * (100**2)
        + 2 * cost.n_params * 60
        + 2 * cost.attn_flop_coeff * (100**2 - 40**2)
    )
    expected_prefill_ms = 10.0 + 8.0 * (60 / 64)
    expected_prefill_mfu = (
        expected_prefill_flops / (expected_prefill_ms / 1000.0) / (peaks.tflops * 1e12)
    )
    assert eff.prefill_mfu == pytest.approx(expected_prefill_mfu)

    # 中位数对应 target_decode_ms = 5.0 ms（忽略 12.0 ms 的 Draft 耗时）
    expected_moved = cost.weight_bytes + 200 * cost.kv_bytes_per_token
    expected_decode_mbu = expected_moved / (5.0 / 1000.0) / (peaks.bandwidth_gbs * 1e9)
    assert eff.decode_mbu == pytest.approx(expected_decode_mbu)

    expected_decode_flops = 2 * cost.n_params * 6 + 4 * cost.attn_flop_coeff * 200 * 3.0
    expected_decode_mfu = expected_decode_flops / (5.0 / 1000.0) / (peaks.tflops * 1e12)
    assert eff.decode_mfu == pytest.approx(expected_decode_mfu)

    # 未知 GPU 峰值安全返回全 None
    unknown_eff = EfficiencyMetrics.compute_for_schedule(
        cost, HardwarePeakSpecs(None, None), runs
    )
    assert unknown_eff == EfficiencyMetrics(None, None, None)


def test_git_info_ignores_benchmark_output_dirs(tmp_path, monkeypatch):
    """验证 git_info 排除 benchmarks/{results,reports}，但保留代码与 specs 判脏。"""
    import subprocess

    import mini_infra.bench.env as env_mod

    def _git(*args: str) -> None:
        subprocess.run(
            ["git", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )

    _git("init")
    _git("config", "user.email", "test@example.com")
    _git("config", "user.name", "Test")
    (tmp_path / "src.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "benchmarks" / "specs").mkdir(parents=True)
    (tmp_path / "benchmarks" / "specs" / "s.yaml").write_text("a: 1\n", encoding="utf-8")
    (tmp_path / "benchmarks" / "results").mkdir(parents=True)
    (tmp_path / "benchmarks" / "results" / "r.json").write_text("{}\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "init")

    monkeypatch.setattr(env_mod, "REPO_ROOT", tmp_path)
    try:
        env_mod.git_info.cache_clear()
        assert env_mod.git_info()["dirty"] is False

        # 修改/新增 benchmarks/results 与 benchmarks/reports 下产物不触发脏树标记
        (tmp_path / "benchmarks" / "results" / "r.json").write_text(
            '{"v": 2}\n', encoding="utf-8"
        )
        (tmp_path / "benchmarks" / "reports").mkdir(parents=True)
        (tmp_path / "benchmarks" / "reports" / "SUMMARY.md").write_text(
            "# ok\n", encoding="utf-8"
        )
        env_mod.git_info.cache_clear()
        assert env_mod.git_info()["dirty"] is False

        # 修改 benchmarks/specs 或代码文件仍严格判脏
        (tmp_path / "benchmarks" / "specs" / "s.yaml").write_text(
            "a: 2\n", encoding="utf-8"
        )
        env_mod.git_info.cache_clear()
        assert env_mod.git_info()["dirty"] is True
    finally:
        env_mod.git_info.cache_clear()
