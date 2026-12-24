"""bench.scheduler.run_case 与 run_suite 的单元测试（CPU 可运行，使用 tiny_model）。"""

from dataclasses import dataclass
from typing import Any

import torch

from mini_infra.bench.cases import BenchmarkCase, CaseDimension, WorkloadProfile
from mini_infra.bench.correctness import CorrectnessReport
from mini_infra.bench.efficiency import HardwarePeakSpecs
from mini_infra.bench.result import build_benchmark_record
from mini_infra.bench.scheduler import (
    extract_workload_profile,
    format_table,
    run_case,
    run_suite,
)
from mini_infra.bench.scheduler.run_case import run_dense_case_once
from mini_infra.bench.suite import load_benchmark_suite
from mini_infra.core import (
    DenseCacheConfig,
    PagedCacheConfig,
    SchedulerConfig,
    make_requests,
)
from mini_infra.engine import BatchingMethod, EngineConfig
from mini_infra.verification.smoke import build_tiny_model


def test_parse_args_scheduler_sweep():
    from mini_infra.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        [
            "bench",
            "sweep",
            "--engine",
            "scheduler",
            "--tag",
            "dev",
            "--suite",
            "fixed-vs-continuous-variable-output-length",
            "--repeats",
            "2",
            "--interleave",
            "batching_method",
            "--dry-run",
        ]
    )
    assert args.tag == "dev"
    assert args.engine == "scheduler"
    assert args.suite == ["fixed-vs-continuous-variable-output-length"]
    assert args.repeats == 2
    assert args.interleave == ["batching_method"]
    assert args.dry_run is True


def test_scheduler_suite_subcommand_removed():
    import pytest

    from mini_infra.cli import build_parser

    parser = build_parser()
    # 验证旧的 bench scheduler suite 子命令已被彻底移除（由 bench sweep 统一接管）
    with pytest.raises(SystemExit):
        parser.parse_args(["bench", "scheduler", "suite", "--tag", "dev"])


def test_parse_args_scheduler_case():
    from mini_infra.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "dev",
            "--batching-method",
            "continuous-batching",
            "--max-running-requests",
            "2",
        ]
    )
    assert args.tag == "dev"
    assert args.caching_method == "dense-kv-cache"
    assert args.batching_method == "continuous-batching"
    assert args.block_size == 16
    assert args.num_blocks is None
    assert args.max_running_requests == 2

    paged_args = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "dev",
            "--caching-method",
            "paged-kv-cache",
            "--batching-method",
            "continuous-batching",
            "--block-size",
            "32",
            "--num-blocks",
            "128",
            "--max-running-requests",
            "4",
        ]
    )
    assert paged_args.caching_method == "paged-kv-cache"
    assert paged_args.block_size == 32
    assert paged_args.num_blocks == 128
    assert paged_args.max_running_requests == 4


def test_handle_scheduler_case_paged_on_cpu(tmp_path, monkeypatch):
    """验证 handle_case 在 paged-kv-cache 模式下透传 PagedCacheConfig 并落盘。"""
    import json

    from mini_infra.bench.correctness import CorrectnessReport
    from mini_infra.cli import build_parser
    from mini_infra.cli.commands.bench import scheduler as sched_cmd
    from mini_infra.core.block_manager import PagedCacheConfig
    from mini_infra.worker import WorkerResourcePool

    assert not hasattr(sched_cmd, "load_model")
    tiny_model = build_tiny_model()
    captured_correctness_kwargs = {}

    def fake_check_correctness(
        model_config,
        tokenizer,
        config,
        device,
        update_golden=False,
        *,
        resource_pool=None,
    ):
        captured_correctness_kwargs["config"] = config
        return CorrectnessReport(
            checked=True, passed=True, match_ratio=1.0, updated_golden=False
        )

    monkeypatch.setattr(sched_cmd, "require_cuda", lambda: torch.device("cpu"))
    monkeypatch.setattr(sched_cmd, "resolve_model_directory", lambda model, rev: tmp_path)
    monkeypatch.setattr(sched_cmd, "Qwen3Tokenizer", lambda model_dir: object())
    monkeypatch.setattr(
        WorkerResourcePool,
        "acquire_model",
        lambda self, model_config, device: tiny_model,
    )
    monkeypatch.setattr(sched_cmd, "check_correctness", fake_check_correctness)
    monkeypatch.setattr(
        sched_cmd,
        "gpu_info",
        lambda device: {"gpu": "CPU", "torch": torch.__version__},
    )

    out_path = tmp_path / "paged_case.json"
    parser = build_parser()
    args = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "dev",
            "--caching-method",
            "paged-kv-cache",
            "--batching-method",
            "continuous-batching",
            "--block-size",
            "4",
            "--num-blocks",
            "32",
            "--request-count",
            "2",
            "--prompt-length",
            "4",
            "--output-budget",
            "2",
            "--max-running-requests",
            "2",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--output",
            str(out_path),
        ]
    )
    ret = sched_cmd.handle_case(args)
    assert ret == 0
    assert captured_correctness_kwargs["config"] == EngineConfig(
        PagedCacheConfig(block_size=4, num_blocks=32),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )
    assert out_path.exists()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert (
        saved["engine_config"]
        == "paged-kv-cache(block_size=4,num_blocks=32)+continuous-batching+mrr=2"
    )
    assert saved["cases"][0]["memory"]["kv_cache"]["paged_cache"]["block_size"] == 4
    assert saved["cases"][0]["memory"]["kv_cache"]["paged_cache"]["num_blocks"] == 32


def test_handle_scheduler_case_default_output_to_case_dir(tmp_path, monkeypatch):
    """验证 handle_case 未指定 --output 时默认写入 CASE_DIR (benchmarks/case)。"""
    from mini_infra.bench.correctness import CorrectnessReport
    from mini_infra.cli import build_parser
    from mini_infra.cli.commands.bench import scheduler as sched_cmd
    from mini_infra.worker import WorkerResourcePool

    tiny_model = build_tiny_model()
    monkeypatch.setattr(sched_cmd, "require_cuda", lambda: torch.device("cpu"))
    monkeypatch.setattr(sched_cmd, "resolve_model_directory", lambda model, rev: tmp_path)
    monkeypatch.setattr(sched_cmd, "Qwen3Tokenizer", lambda model_dir: object())
    monkeypatch.setattr(
        WorkerResourcePool,
        "acquire_model",
        lambda self, model_config, device: tiny_model,
    )
    monkeypatch.setattr(
        sched_cmd,
        "check_correctness",
        lambda *args, **kwargs: CorrectnessReport(
            checked=True, passed=True, match_ratio=1.0, updated_golden=False
        ),
    )
    monkeypatch.setattr(
        sched_cmd,
        "gpu_info",
        lambda device: {"gpu": "CPU", "torch": torch.__version__},
    )

    fake_case_dir = tmp_path / "case"
    monkeypatch.setattr(sched_cmd, "CASE_DIR", fake_case_dir)

    parser = build_parser()
    args = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "test-tag",
            "--caching-method",
            "dense-kv-cache",
            "--batching-method",
            "continuous-batching",
            "--request-count",
            "2",
            "--prompt-length",
            "4",
            "--output-budget",
            "2",
            "--max-running-requests",
            "2",
            "--warmup",
            "0",
            "--repeats",
            "1",
        ]
    )
    ret = sched_cmd.handle_case(args)
    assert ret == 0
    saved_files = list(fake_case_dir.glob("*_test-tag.json"))
    assert len(saved_files) == 1
    assert saved_files[0].exists()


def test_run_scheduler_case_and_step_on_cpu(tiny_model_config):
    """验证 legacy Dense 单步执行与单用例 run_case 仅执行单一策略。"""
    model = build_tiny_model()
    device = torch.device("cpu")
    requests = tuple(make_requests([[1, 2, 3], [4, 5]], [2, 3], [0.0, 10.0]))
    config = EngineConfig(
        DenseCacheConfig(),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )
    case = BenchmarkCase(
        profile=WorkloadProfile.from_requests("test-cont-case", requests),
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=DenseCacheConfig(),
        scheduler_config=SchedulerConfig(max_running_requests=2),
        suite_name="test-cont-case",
        engine="scheduler",
    )

    # 1. 验证 legacy Dense 单步执行与 extract_workload_profile
    single_res = run_dense_case_once(
        tiny_model_config, device, case, vocab_size=model.config.vocab_size
    )
    assert single_res.metrics.e2e_wall_ms > 0
    assert len(single_res.sequences) == 2
    sw = extract_workload_profile(single_res, workload_id=case.workload_id)
    assert sw.num_total_requests == 2

    # 2. 验证多轮 run_case
    case_res = run_case(
        model=model,
        device=device,
        case=case,
        warmup=1,
        repeats=2,
        model_config=tiny_model_config,
    )

    assert case_res.key.engine_config == config
    assert case_res.key.workload_id == "test-cont-case"
    assert case_res.repeats == 2
    assert case_res.warmup == 1
    assert case_res.workload == sw
    assert case_res.metrics.e2e_wall_ms.mean > 0
    assert case_res.metrics.throughput_req_s.mean > 0
    assert case_res.schedule_metrics.ttft_ms_p95.mean > 0
    assert case_res.memory.kv_cache.peak_live_kv_cache_mb > 0
    assert case_res.packing is not None
    assert case_res.packing.slot_utilization.mean > 0
    assert case_res.packing.running_capacity_utilization is not None
    assert case_res.packing.running_capacity_utilization.mean > 0
    assert len(case_res.sample_events) > 0
    print(case_res.format_summary())


def test_run_scheduler_suite_on_cpu(tmp_path, tiny_model_config):
    """验证套件执行器 run_suite 支持 plan 驱动并导出统一 SchedulerBenchmarkRecord。"""
    model = build_tiny_model()
    device = torch.device("cpu")
    spec_path = tmp_path / "tiny-fixed-vs-continuous.yaml"
    spec_path.write_text(
        """
name: tiny-fixed-vs-continuous
execution: {warmup: 0, repeats: 2, interleave: [batching_method]}
system:
  engine_mode: scheduler
  batching_method: fixed-batching
  caching_spec: dense-kv-cache
  scheduler_spec:
    max_running_requests: 4
sweep:
  system:
    batching_method: [fixed-batching, continuous-batching]
workload:
  id: variable_output_length
  count: 2
  prompt_len: 4
  output_len: {alternating: [2, 3]}
""",
        encoding="utf-8",
    )
    suite = load_benchmark_suite(spec_path, expected_engine="scheduler")

    cases = run_suite(
        model=model,
        device=device,
        suite=suite,
        vocab_size=model.config.vocab_size,
        warmup=0,
        repeats=2,
        interleave=(CaseDimension.BATCHING_METHOD,),
        model_config=tiny_model_config,
    )

    assert len(cases) == 2
    assert {c.key.engine_config.batching_method for c in cases} == {
        BatchingMethod.FIXED,
        BatchingMethod.CONTINUOUS,
    }

    # 验证控制台表格打印无异常
    print(format_table(cases, suite_name=suite.name))

    # 验证完整结果构建
    class DummyArgs:
        tag = "test-tag"
        suite = "fixed-vs-continuous-variable-output-length"
        model = "dummy-model"
        revision = "main"

    record = build_benchmark_record(
        args=DummyArgs(),
        model=model,
        engine_config_label="suite(kv-cache+fixed-batching,kv-cache+continuous-batching)",
        cases=cases,
        correctness=CorrectnessReport(
            checked=True, passed=True, match_ratio=1.0, updated_golden=False
        ),
        env={"gpu": "CPU"},
        peaks=HardwarePeakSpecs(bandwidth_gbs=None, tflops=None),
        cost=None,
        git={"commit": "abc", "dirty": False},
        warmup=0,
        repeats=2,
        suite_info=suite.to_dict(),
        engine="scheduler",
    )
    assert record.engine == "scheduler"
    assert record.suite is not None
    assert record.suite["name"] == "tiny-fixed-vs-continuous"
    assert record.suite["spec"]["workload"]["count"] == 2
    assert len(record.cases) == 2


def test_run_scheduler_paged_case_on_cpu(tiny_model_config):
    """验证 run_case 经纯配置 ModelConfig 支持 Paged 缓存模式并正确采集 paged_cache
    画像。"""
    model = build_tiny_model()
    device = torch.device("cpu")
    requests = tuple(make_requests([[1, 2, 3, 4], [5, 6]], [2, 3], [0.0, 5.0]))
    paged_config = PagedCacheConfig(block_size=4)
    config = EngineConfig(
        paged_config,
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )

    case = BenchmarkCase(
        profile=WorkloadProfile.from_requests("stress_case", requests),
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=paged_config,
        scheduler_config=SchedulerConfig(max_running_requests=2),
        suite_name="test-paged-case",
        engine="scheduler",
    )

    case_res = run_case(
        model=model,
        device=device,
        case=case,
        warmup=1,
        repeats=2,
        model_config=tiny_model_config,
    )
    assert case_res.key.engine_config == config
    assert case_res.key.workload_id == "stress_case"
    assert case_res.memory.kv_cache.paged_cache is not None
    assert case_res.memory.kv_cache.paged_cache.block_size == 4
    assert case_res.memory.kv_cache.paged_cache.peak_used_blocks > 0
    assert case_res.memory.kv_cache.paged_cache.block_cold_allocation_count > 0


def test_run_scheduler_suite_multi_workload_on_cpu(tiny_model_config):
    """验证 run_suite 在多 workload_id 情况下能正确归集每个 case 的独立测量结果。"""
    model = build_tiny_model()
    device = torch.device("cpu")
    req_w0 = tuple(make_requests([[1, 2], [3, 4]], [2, 2], [0.0, 0.0]))
    req_w1 = tuple(make_requests([[5, 6, 7], [8, 9, 10]], [1, 1], [0.0, 0.0]))

    paged_config = PagedCacheConfig(block_size=4)
    dense_cfg = EngineConfig(
        DenseCacheConfig(),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )
    paged_cfg = EngineConfig(
        paged_config,
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )

    cases = [
        BenchmarkCase(
            profile=WorkloadProfile.from_requests("workload_0", req_w0),
            batching_method=BatchingMethod.CONTINUOUS,
            kv_cache_config=DenseCacheConfig(),
            scheduler_config=SchedulerConfig(max_running_requests=2),
            suite_name="multi-workload-suite",
            engine="scheduler",
        ),
        BenchmarkCase(
            profile=WorkloadProfile.from_requests("workload_0", req_w0),
            batching_method=BatchingMethod.CONTINUOUS,
            kv_cache_config=paged_config,
            scheduler_config=SchedulerConfig(max_running_requests=2),
            suite_name="multi-workload-suite",
            engine="scheduler",
        ),
        BenchmarkCase(
            profile=WorkloadProfile.from_requests("workload_1", req_w1),
            batching_method=BatchingMethod.CONTINUOUS,
            kv_cache_config=DenseCacheConfig(),
            scheduler_config=SchedulerConfig(max_running_requests=2),
            suite_name="multi-workload-suite",
            engine="scheduler",
        ),
        BenchmarkCase(
            profile=WorkloadProfile.from_requests("workload_1", req_w1),
            batching_method=BatchingMethod.CONTINUOUS,
            kv_cache_config=paged_config,
            scheduler_config=SchedulerConfig(max_running_requests=2),
            suite_name="multi-workload-suite",
            engine="scheduler",
        ),
    ]

    @dataclass
    class DummyMultiWorkloadSuite:
        cases: tuple[BenchmarkCase, ...]
        name: str = "multi-workload-suite"
        warmup: int = 0
        repeats: int = 2
        max_running_requests: int = 2
        interleave: tuple[CaseDimension, ...] = (
            CaseDimension.CACHING_METHOD,
            CaseDimension.BLOCK_SIZE,
        )
        comparison: Any = None

        def engine_configs(self):
            return [dense_cfg, paged_cfg]

    suite = DummyMultiWorkloadSuite(cases=tuple(cases))
    results = run_suite(
        model=model,
        device=device,
        suite=suite,
        vocab_size=model.config.vocab_size,
        warmup=0,
        repeats=2,
        model_config=tiny_model_config,
    )

    assert len(results) == 4
    # 验证返回顺序与 cases 一致，且负载规格与各 case 匹配
    assert results[0].workload.prompt_lens == (2, 2)
    assert results[0].key.engine_config == dense_cfg
    assert results[1].workload.prompt_lens == (2, 2)
    assert results[1].key.engine_config == paged_cfg
    assert results[2].workload.prompt_lens == (3, 3)
    assert results[2].key.engine_config == dense_cfg
    assert results[3].workload.prompt_lens == (3, 3)
    assert results[3].key.engine_config == paged_cfg


def test_scheduler_suite_dry_run_main(capsys):
    """验证 bench sweep --dry-run 参数无需 GPU 与模型即可打印执行计划。"""
    from mini_infra.cli import main

    ret = main(
        [
            "bench",
            "sweep",
            "--engine",
            "scheduler",
            "--tag",
            "dev",
            "--dry-run",
            "--suite",
            "fixed-vs-continuous-variable-output-length",
            "--repeats",
            "2",
            "--interleave",
            "batching_method",
        ]
    )
    assert ret == 0

    captured = capsys.readouterr().out
    assert (
        "=== [Dry Run] Suite: fixed-vs-continuous-variable-output-length ===" in captured
    )
    assert "Scheduler 基准评测执行计划" in captured
    assert "warmup" in captured
    assert "repeat 1" in captured


def test_parse_args_scheduler_case_batching_policy():
    from mini_infra.cli import build_parser

    parser = build_parser()
    default_args = parser.parse_args(["bench", "scheduler", "case", "--tag", "dev"])
    assert default_args.batching_policy == "prefill-first"
    assert default_args.token_budget is None

    args = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "dev",
            "--batching-policy",
            "token-budget",
            "--token-budget",
            "64",
        ]
    )
    assert args.batching_policy == "token-budget"
    assert args.token_budget == 64


def test_handle_scheduler_case_token_budget_on_cpu(tmp_path, monkeypatch):
    """验证 handle_case 透传 TokenBudgetConfig，并在记录中写出 engine_config 后缀与步数类
    指标。"""
    import json

    import pytest

    from mini_infra.cli import build_parser
    from mini_infra.cli.commands.bench import scheduler as sched_cmd
    from mini_infra.core import SchedulerConfig, TokenBudgetConfig
    from mini_infra.worker import WorkerResourcePool

    tiny_model = build_tiny_model()
    captured: dict[str, EngineConfig] = {}

    def fake_check_correctness(
        model_config,
        tokenizer,
        config,
        device,
        update_golden=False,
        *,
        resource_pool=None,
    ):
        captured["config"] = config
        return CorrectnessReport(
            checked=True, passed=True, match_ratio=1.0, updated_golden=False
        )

    monkeypatch.setattr(sched_cmd, "require_cuda", lambda: torch.device("cpu"))
    monkeypatch.setattr(sched_cmd, "resolve_model_directory", lambda model, rev: tmp_path)
    monkeypatch.setattr(sched_cmd, "Qwen3Tokenizer", lambda model_dir: object())
    monkeypatch.setattr(
        WorkerResourcePool,
        "acquire_model",
        lambda self, model_config, device: tiny_model,
    )
    monkeypatch.setattr(sched_cmd, "check_correctness", fake_check_correctness)
    monkeypatch.setattr(
        sched_cmd,
        "gpu_info",
        lambda device: {"gpu": "CPU", "torch": torch.__version__},
    )

    out_path = tmp_path / "token_budget_case.json"
    parser = build_parser()
    common = [
        "bench",
        "scheduler",
        "case",
        "--tag",
        "dev",
        "--request-count",
        "3",
        "--prompt-length",
        "4",
    ]
    common += [
        "--output-budget",
        "3",
        "--max-running-requests",
        "2",
        "--warmup",
        "0",
        "--repeats",
        "1",
    ]
    args = parser.parse_args(
        [
            *common,
            "--batching-policy",
            "token-budget",
            "--token-budget",
            "4",
            "--output",
            str(out_path),
        ]
    )
    assert sched_cmd.handle_case(args) == 0
    assert captured["config"].scheduler_config == SchedulerConfig(
        max_running_requests=2,
        batching_policy=TokenBudgetConfig(4),
    )

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert (
        saved["engine_config"]
        == "dense-kv-cache+continuous-batching+mrr=2+token-budget(token_budget=4)"
    )
    schedule = saved["cases"][0]["schedule"]
    # 预算 4 每次只放行 1 个 4-token 请求，decode protection 隔开每次 Prefill
    assert schedule["num_prefill_steps"]["median"] == 3
    assert schedule["max_consecutive_prefill_steps"]["median"] == 1
    assert schedule["num_oversize_prefill_steps"]["median"] == 0

    # CLI 边界校验：token-budget 仅支持 continuous-batching
    fixed_args = parser.parse_args(
        [
            *common,
            "--batching-method",
            "fixed-batching",
            "--batching-policy",
            "token-budget",
            "--token-budget",
            "4",
        ]
    )
    with pytest.raises(ValueError, match="continuous-batching"):
        sched_cmd.handle_case(fixed_args)


def test_run_scheduler_token_budget_suite_on_cpu(tmp_path, tiny_model_config):
    """验证 scheduler_spec 扫描轴端到端：展开、执行、对比与 Record 校验（含 CaseKeyRecord
    新字段）。"""
    from mini_infra.bench.comparison import compute_comparisons
    from mini_infra.bench.result import validate_benchmark_record

    model = build_tiny_model()
    device = torch.device("cpu")
    spec_path = tmp_path / "tiny-token-budget.yaml"
    spec_path.write_text(
        """
name: tiny-token-budget
execution: {warmup: 0, repeats: 1, interleave: [batching_policy, token_budget]}
system:
  engine_mode: scheduler
  batching_method: continuous-batching
  caching_spec: dense-kv-cache
sweep:
  system:
    scheduler_spec:
      - {max_running_requests: 2, batching_policy: prefill-first}
      - {max_running_requests: 2, batching_policy: {kind: token-budget, token_budget: 4}}
workload:
  id: burst
  groups:
    - {count: 1, prompt_len: 4, output_len: 3, arrival_ms: 0}
    # 首次 Prefill 执行期间到达：prefill-first 立即再 Prefill（连续 2 步），token-budget 先插入 Decode
    - {count: 2, prompt_len: 4, output_len: 3, arrival_ms: 0.001}
comparison:
  group_by: [workload_id]
  baseline: {batching_policy: prefill-first}
  metrics:
    - {path: schedule_metrics.itl_ms_max, kind: reduction}
""",
        encoding="utf-8",
    )
    suite = load_benchmark_suite(spec_path, expected_engine="scheduler")
    cases = run_suite(
        model=model,
        device=device,
        suite=suite,
        vocab_size=model.config.vocab_size,
        warmup=0,
        repeats=1,
        interleave=suite.interleave,
        model_config=tiny_model_config,
    )
    by_policy = {c.key.batching_policy: c for c in cases}
    assert by_policy["prefill-first"].key.token_budget is None
    assert by_policy["token-budget"].key.token_budget == 4
    assert (
        by_policy["prefill-first"].schedule_metrics.max_consecutive_prefill_steps.median
        == 2
    )
    assert (
        by_policy["token-budget"].schedule_metrics.max_consecutive_prefill_steps.median
        == 1
    )
    assert "budget 4" in by_policy["token-budget"].format_summary()
    assert "budget" not in by_policy["prefill-first"].format_summary()
    print(format_table(cases, suite_name=suite.name))

    assert suite.comparison is not None
    comparisons = compute_comparisons(cases, suite.comparison)
    assert len(comparisons) == 1
    assert "(budget=4)" in comparisons[0].format_summary()

    class DummyArgs:
        tag = "test-tag"

    record = build_benchmark_record(
        args=DummyArgs(),
        model=model,
        engine_config_label="suite(tiny-token-budget)",
        cases=cases,
        correctness=CorrectnessReport(
            checked=True, passed=True, match_ratio=1.0, updated_golden=False
        ),
        env={"gpu": "CPU"},
        peaks=HardwarePeakSpecs(bandwidth_gbs=None, tflops=None),
        cost=None,
        git={"commit": "abc", "dirty": False},
        warmup=0,
        repeats=1,
        engine="scheduler",
        comparisons=comparisons,
    )
    validated = validate_benchmark_record(record.model_dump())
    candidate_key = validated.comparisons[0].candidate_key
    assert candidate_key.batching_policy == "token-budget"
    assert candidate_key.token_budget == 4
    assert validated.comparisons[0].baseline_key.batching_policy is None
    assert validated.cases[1].schedule.max_consecutive_prefill_steps is not None


def _save_tiny_bench_model_dir(directory, *, seed: int = 17):
    import dataclasses
    import json

    from safetensors.torch import save_file

    from mini_infra.model import Qwen3Config, Qwen3ForCausalLM

    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype="float32",
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    (directory / "config.json").write_text(
        json.dumps(dataclasses.asdict(cfg)), encoding="utf-8"
    )
    save_file(
        {
            k: v.detach().cpu().contiguous()
            for k, v in model.state_dict().items()
            if k != "lm_head.weight"
        },
        str(directory / "model.safetensors"),
    )
    return directory


def test_run_suite_interleaved_paged_reuses_resident_engines_and_closes_between_groups(
    tmp_path, monkeypatch
):
    """交错多组 Paged run_suite：跨组权重加载仅 1 次、同组每用例仅构引擎/分 KV 池/录图
    1 次，跨组切换前先 close() 上一组实例并共享同一 CUDA graph pool。"""
    import mini_infra.worker.paged_runner as paged_runner_mod
    import mini_infra.worker.resource_pool as resource_pool_mod
    from mini_infra.engine import EngineCore
    from mini_infra.model import ModelConfig
    from mini_infra.worker import (
        CudaGraphMode,
        PagedBlockCache,
        PagedRunner,
        WorkerResourcePool,
    )

    model_dir = _save_tiny_bench_model_dir(tmp_path / "model")
    model_config = ModelConfig(str(model_dir), dtype="float32")
    device = torch.device("cpu")

    # CPU 假 CUDA Graph 替身：记录 graph pool 与 capture 次数
    pool_counter = [0]
    pools_seen: list[tuple[int, int] | None] = []
    capture_calls = 0

    def _fake_pool_handle() -> tuple[int, int]:
        pool_counter[0] += 1
        return (0, pool_counter[0])

    class _FakeFullWrapper:
        def __init__(self, pool=None) -> None:
            pools_seen.append(pool)
            self._captured: dict[int, tuple[object, object]] = {}

        def warmup(self, runnable, inputs) -> None:
            runnable(inputs)

        def capture(self, runnable, inputs) -> None:
            nonlocal capture_calls
            capture_calls += 1
            self._captured[inputs.input_ids.shape[0]] = (runnable, inputs)

        def replay(self, batch_size: int):
            runnable, inputs = self._captured[batch_size]
            return runnable(inputs)  # type: ignore[operator]

    orig_init_common = PagedRunner._init_common

    def _allow_cpu_cudagraph_init(self, *, cudagraph_mode="none", **kwargs):
        orig_init_common(self, cudagraph_mode="none", **kwargs)
        self.cudagraph_mode = CudaGraphMode.from_str(cudagraph_mode)

    monkeypatch.setattr(torch.cuda, "graph_pool_handle", _fake_pool_handle)
    monkeypatch.setattr(paged_runner_mod, "CudaGraphWrapper", _FakeFullWrapper)
    monkeypatch.setattr(PagedRunner, "_init_common", _allow_cpu_cudagraph_init)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device=None: 0)

    load_calls = 0
    orig_load = resource_pool_mod.load_model

    def _counted_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return orig_load(*args, **kwargs)

    kv_cache_calls = 0
    orig_kv_init = PagedBlockCache.__init__

    def _counted_kv_init(self, *args, **kwargs):
        nonlocal kv_cache_calls
        kv_cache_calls += 1
        return orig_kv_init(self, *args, **kwargs)

    lifecycle: list[str] = []
    live_engines: set[int] = set()
    max_live_engines = 0
    orig_init_runtime = EngineCore._init_runtime
    orig_close = EngineCore.close

    def _tracked_init_runtime(self, *args, **kwargs):
        nonlocal max_live_engines
        orig_init_runtime(self, *args, **kwargs)
        live_engines.add(id(self))
        max_live_engines = max(max_live_engines, len(live_engines))
        lifecycle.append("init")

    def _tracked_close(self):
        was_live = id(self) in live_engines
        orig_close(self)
        if was_live:
            live_engines.remove(id(self))
            lifecycle.append("close")

    monkeypatch.setattr(resource_pool_mod, "load_model", _counted_load)
    monkeypatch.setattr(PagedBlockCache, "__init__", _counted_kv_init)
    monkeypatch.setattr(EngineCore, "_init_runtime", _tracked_init_runtime)
    monkeypatch.setattr(EngineCore, "close", _tracked_close)

    # 2 组 workload × 2 个 Paged 配置（none vs full-decode，按 cudagraph_mode 交替），
    # 每用例 warmup=1, repeats=2（共 12 步，每组 6 步）
    spec_path = tmp_path / "tiny-interleaved-cg.yaml"
    spec_path.write_text(
        """name: tiny-interleaved-cg
execution: {warmup: 1, repeats: 2, interleave: [cudagraph_mode]}
system:
  engine_mode: scheduler
  batching_method: continuous-batching
  caching_spec: {kind: paged-kv-cache, block_size: 4, prefix_caching: true}
  scheduler_spec:
    max_running_requests: 1
    batching_policy: {kind: ragged-batch, token_budget: 16}
sweep:
  system:
    cudagraph_mode: [none, full-decode]
  workload:
    plen: [6, 8]
workload:
  vars: {plen: 6}
  id: g_p${plen}
  shared_prefix_len: 4
  groups: [{count: 2, prompt_len: "${plen}", output_len: 2}]
""",
        encoding="utf-8",
    )
    suite = load_benchmark_suite(spec_path, expected_engine="scheduler")

    with WorkerResourcePool() as pool:
        model = pool.acquire_model(model_config, device)
        results = run_suite(
            model=model,
            device=device,
            suite=suite,
            vocab_size=model.config.vocab_size,
            model_config=model_config,
            resource_pool=pool,
        )

    assert len(results) == 4
    # 跨组与全部用例仅加载 1 次权重、创建 1 次 graph pool handle
    assert load_calls == 1
    assert pool_counter[0] == 1
    assert len(pools_seen) == 2 and set(pools_seen) == {(0, 1)}
    # 2 组 × 2 用例 = 4 个常驻引擎与 4 次 KV 池分配（远小于 12 次总执行步）
    assert kv_cache_calls == 4
    # 两个 full-decode 用例（max_running_requests=1 -> 1 桶）各仅录图 1 次
    assert capture_calls == 2
    # 组 0 的 2 个引擎必须在组 1 的引擎初始化之前全部 close()，且并发存活数 <= 2
    assert max_live_engines == 2
    assert live_engines == set()
    assert lifecycle == [
        "init",
        "init",
        "close",
        "close",
        "init",
        "init",
        "close",
        "close",
    ]
    # 每轮 repeat 均重置 prefix cache：每组 2 个请求中第 2 条命中 4 Token × 2 repeats = 8
    for res in results:
        paged = res.memory.kv_cache.paged_cache
        assert paged is not None
        assert paged.prefix_cache_hit_tokens == 2 * 4
