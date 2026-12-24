"""lockstep 模式下 suites（YAML 声明 → BenchmarkSuite → BenchmarkCase）与 run_suite 接入的
单元测试（CPU 可运行）。"""

import json
from pathlib import Path

import pytest
import torch

from mini_infra.bench.cases import (
    BenchmarkCase,
    SyntheticPrompts,
    WorkloadProfile,
)
from mini_infra.bench.lockstep.run_case import run_case
from mini_infra.bench.spec.suite.loader import load_suite_spec
from mini_infra.bench.suite import (
    BenchmarkSuite,
    get_all_benchmark_suites,
    get_benchmark_suite,
    list_benchmark_suite_names,
    load_benchmark_suite,
)
from mini_infra.core import DenseCacheConfig, SchedulerConfig
from mini_infra.engine import BatchingMethod, EngineConfig


def _tiny_suite(tmp_path: Path, name: str, body: str) -> BenchmarkSuite:
    path = tmp_path / f"{name}.yaml"
    path.write_text(f"name: {name}\n{body}", encoding="utf-8")
    return load_benchmark_suite(path, expected_engine="lockstep")


def _run_cases(suite: BenchmarkSuite, model_config):
    device = torch.device("cpu")
    return [
        run_case(
            model_config=model_config,
            device=device,
            case=case,
            warmup=suite.warmup,
            repeats=suite.repeats,
        )
        for case in suite.cases
    ]


def test_lockstep_suites_registry():
    assert list_benchmark_suite_names("lockstep") == [
        "serial-vs-fixed-batch-throughput",
        "uniform-vs-variable-budget-slots",
        "uniform-vs-variable-prompt-padding",
    ]
    for suite in get_all_benchmark_suites("lockstep"):
        assert isinstance(suite, BenchmarkSuite)
        assert suite.engine == "lockstep"
        assert isinstance(suite.cases, tuple)
        assert len(suite) == len(suite.cases)
        assert list(suite) == list(suite.cases)
        assert get_benchmark_suite("lockstep", suite.name).name == suite.name
    with pytest.raises(ValueError, match="未知 lockstep suite"):
        get_benchmark_suite("lockstep", "nope")


def test_load_lockstep_suite_rejects_other_engine(tmp_path):
    path = tmp_path / "demo.yaml"
    path.write_text(
        "name: demo\nsystem: {engine_mode: scheduler, batching_method: fixed-batching,"
        " caching_spec: dense-kv-cache, scheduler_spec: {max_running_requests: 2}}\n"
        "workload: {id: w, count: 1, prompt_len: 8, output_len: 4}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="engine 必须是 lockstep"):
        load_benchmark_suite(path, expected_engine="lockstep")


def test_serial_vs_fixed_batch_throughput_cases_nest_batch_size_outside_mode():
    suite = get_benchmark_suite("lockstep", "serial-vs-fixed-batch-throughput")
    assert (suite.warmup, suite.repeats) == (1, 3)
    cases = suite.cases
    assert len(cases) == 5 * 2
    assert [
        (c.workload_profile.num_total_requests, c.engine_config.batching_method)
        for c in cases[:4]
    ] == [
        (1, BatchingMethod.NONE),
        (1, BatchingMethod.FIXED),
        (2, BatchingMethod.NONE),
        (2, BatchingMethod.FIXED),
    ]
    assert [c.workload_profile.num_total_requests for c in cases[::2]] == [
        1,
        2,
        4,
        8,
        16,
    ]
    assert all(
        c.workload_profile.prompt_source.prompt_lens
        == (128,) * c.workload_profile.num_total_requests
        and c.workload_profile.output_budgets
        == (32,) * c.workload_profile.num_total_requests
        and c.engine_config.has_kv_cache
        for c in cases
    )
    assert [m.batching_method for m in suite.engine_configs()] == [
        BatchingMethod.NONE,
        BatchingMethod.FIXED,
    ]


def test_serial_vs_fixed_batch_throughput_info_is_json_serializable():
    data = get_benchmark_suite("lockstep", "serial-vs-fixed-batch-throughput").to_dict()
    assert data["name"] == "serial-vs-fixed-batch-throughput"
    assert data["engine"] == "lockstep"
    assert data["spec"]["sweep"]["workload"]["num_requests"] == [1, 2, 4, 8, 16]
    json.dumps(data)


def test_uniform_vs_variable_prompt_padding_cases():
    cases = get_benchmark_suite("lockstep", "uniform-vs-variable-prompt-padding").cases
    assert [
        (
            c.workload_profile.num_total_requests,
            c.workload_profile.prompt_source.prompt_lens,
            c.workload_profile.output_budgets,
        )
        for c in cases
    ] == [
        (4, (128, 128, 128, 128), (32, 32, 32, 32)),
        (4, (16, 32, 64, 128), (32, 32, 32, 32)),
    ]
    assert all(
        c.engine_config
        == EngineConfig(DenseCacheConfig(), batching_method=BatchingMethod.FIXED)
        for c in cases
    )


def test_uniform_vs_variable_budget_slots_cases():
    cases = get_benchmark_suite("lockstep", "uniform-vs-variable-budget-slots").cases
    assert [
        (
            c.workload_profile.num_total_requests,
            c.workload_profile.prompt_source.prompt_lens,
            c.workload_profile.output_budgets,
        )
        for c in cases
    ] == [
        (4, (128, 128, 128, 128), (64, 64, 64, 64)),
        (4, (128, 128, 128, 128), (8, 16, 32, 64)),
    ]
    assert all(
        c.engine_config
        == EngineConfig(DenseCacheConfig(), batching_method=BatchingMethod.FIXED)
        for c in cases
    )


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("output_len: 32", "output_len: 1", "输出预算 >= 2"),
        ("num_requests: [1, 2]", "num_requests: []", "不能为空列表"),
        ("num_requests: [1, 2]", "num_requests: [0]", "greater than 0"),
        ("repeats: 1", "repeats: 0", "greater than 0"),
        ("warmup: 0", "warmup: -1", "greater than or equal to 0"),
        (
            "batching_method: [none, fixed-batching]",
            "batching_method: []",
            "at least 1",
        ),
    ],
)
def test_lockstep_suite_rejects_invalid_config(tmp_path, old, new, message):
    body = """execution: {warmup: 0, repeats: 1}
system:
  engine_mode: lockstep
  batching_method: none
  caching_spec: dense-kv-cache
workload:
  vars: {num_requests: 1}
  id: "b_${num_requests}"
  count: "${num_requests}"
  prompt_len: 4
  output_len: 32
sweep:
  system:
    batching_method: [none, fixed-batching]
  workload:
    num_requests: [1, 2]
checks: [{min_output_len: 2}]
"""
    assert old in body
    with pytest.raises(ValueError, match=message):
        _tiny_suite(tmp_path, "demo", body.replace(old, new))


def test_parse_args_sweep_lockstep():
    from mini_infra.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        [
            "bench",
            "sweep",
            "--engine",
            "lockstep",
            "--tag",
            "t",
            "--suite",
            "serial-vs-fixed-batch-throughput",
        ]
    )
    assert args.suite == ["serial-vs-fixed-batch-throughput"]
    assert args.engine == "lockstep"

    # 无法识别的参数直接报错
    for invalid in (
        ["--prompt-lens", "32"],
        ["--batch-size", "2"],
        ["--no-kv-cache"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "bench",
                    "sweep",
                    "--engine",
                    "lockstep",
                    "--tag",
                    "t",
                    "--suite",
                    "serial-vs-fixed-batch-throughput",
                    *invalid,
                ]
            )


def test_lockstep_suite_subcommand_removed():
    from mini_infra.cli import build_parser

    parser = build_parser()
    # 验证旧的 bench lockstep suite 子命令已被彻底移除（由 bench sweep 统一接管）
    with pytest.raises(SystemExit):
        parser.parse_args(["bench", "lockstep", "suite", "--tag", "t"])


def test_serial_vs_fixed_batch_throughput_runs_end_to_end_on_cpu(
    tmp_path, tiny_model_config
):
    """用缩小的 throughput 配置，跑通 serial 与 batch 两条路径的所有用例。"""
    tiny = _tiny_suite(
        tmp_path,
        "tiny-throughput",
        """execution: {warmup: 0, repeats: 1}
system:
  engine_mode: lockstep
  batching_method: none
  caching_spec: dense-kv-cache
workload:
  vars: {num_requests: 1}
  id: "b_${num_requests}"
  count: "${num_requests}"
  prompt_len: 4
  output_len: 2
sweep:
  system:
    batching_method: [none, fixed-batching]
  workload:
    num_requests: [1, 2]
""",
    )
    results = _run_cases(tiny, tiny_model_config)

    assert [
        (r.key.engine_config, r.workload_profile.num_total_requests) for r in results
    ] == [
        (EngineConfig(DenseCacheConfig()), 1),
        (
            EngineConfig(DenseCacheConfig(), batching_method=BatchingMethod.FIXED),
            1,
        ),
        (EngineConfig(DenseCacheConfig()), 2),
        (
            EngineConfig(DenseCacheConfig(), batching_method=BatchingMethod.FIXED),
            2,
        ),
    ]
    for r in results:
        assert set(r.workload_profile.prompt_source.prompt_lens) == {4} and set(
            r.workload_profile.output_budgets
        ) == {2}
        assert (
            r.to_record_dict()["prompt_len"] == 4
            and r.to_record_dict()["max_new_tokens"] == 2
        )
        assert r.metrics.throughput_req_s.median > 0
        assert r.metrics.throughput_tok_s.median > 0


def test_uniform_vs_variable_prompt_padding_runs_end_to_end_on_cpu(
    tmp_path, tiny_model_config
):
    """用缩小的 padding 配置，跑通 uniform 与 variable 两条用例并验证 Padding 有效率。"""
    tiny = _tiny_suite(
        tmp_path,
        "tiny-padding",
        """execution: {warmup: 0, repeats: 1}
system: {engine_mode: lockstep, batching_method: fixed-batching, caching_spec: dense-kv-cache}
workload:
  vars: {scenario: uniform, prompt_len: [4, 4, 4, 4]}
  id: "${scenario}"
  count: 4
  prompt_len: "${prompt_len}"
  output_len: 2
sweep:
  workload:
    - {scenario: uniform, prompt_len: [4, 4, 4, 4]}
    - {scenario: variable, prompt_len: {ladder: {max: 4, floor: 1}}}
""",
    )
    res_homo, res_mixed = _run_cases(tiny, tiny_model_config)

    # uniform: [4, 4, 4, 4]，padding efficiency 应该为 100%
    assert res_homo.workload_profile.num_total_requests == 4
    assert res_homo.workload_profile.prompt_source.prompt_lens == (4, 4, 4, 4)
    assert (
        res_homo.packing is not None and res_homo.packing.padding_efficiency.mean == 1.0
    )

    # variable: [max(1, 4//8), max(1, 4//4), max(1, 4//2), 4] = [1, 1, 2, 4]
    assert res_mixed.workload_profile.prompt_source.prompt_lens == (1, 1, 2, 4)
    assert (
        res_mixed.packing is not None
        and res_mixed.packing.padding_efficiency.mean == (1 + 1 + 2 + 4) / 16
    )
    assert res_mixed.packing.padding_efficiency.mean < 1.0


def test_uniform_vs_variable_budget_slots_runs_end_to_end_on_cpu(
    tmp_path, tiny_model_config
):
    """用缩小的 slots 配置，跑通 uniform 与 variable 两条用例并验证 batch slot 利用率。"""
    tiny = _tiny_suite(
        tmp_path,
        "tiny-slots",
        """execution: {warmup: 0, repeats: 1}
system: {engine_mode: lockstep, batching_method: fixed-batching, caching_spec: dense-kv-cache}
workload:
  vars: {scenario: uniform, output_len: [4, 4, 4, 4]}
  id: "${scenario}"
  count: 4
  prompt_len: [4, 4, 4, 4]
  output_len: "${output_len}"
sweep:
  workload:
    - {scenario: uniform, output_len: [4, 4, 4, 4]}
    - {scenario: variable, output_len: {ladder: {max: 4, floor: 2}}}
""",
    )
    res_uniform, res_variable = _run_cases(tiny, tiny_model_config)

    # uniform: [4, 4, 4, 4]，slot utilization 应该为 100%
    assert res_uniform.workload_profile.output_budgets == (4, 4, 4, 4)
    assert (
        res_uniform.packing is not None
        and res_uniform.packing.slot_utilization.mean == 1.0
    )

    # variable: [max(2, 4//8), max(2, 4//4), max(2, 4//2), 4] = [2, 2, 2, 4]，slot
    # utilization = 10 / 16
    assert res_variable.workload_profile.prompt_source.prompt_lens == (4, 4, 4, 4)
    assert res_variable.workload_profile.output_budgets == (2, 2, 2, 4)
    assert (
        res_variable.packing is not None
        and res_variable.packing.slot_utilization.mean == (2 + 2 + 2 + 4) / 16
    )
    assert res_variable.packing.slot_utilization.mean < 1.0


def test_run_suite_drives_cases_in_order(tmp_path, tiny_model_config):
    from mini_infra.bench.lockstep.run_suite import run_suite

    tiny = _tiny_suite(
        tmp_path,
        "tiny-run-suite",
        """execution: {warmup: 0, repeats: 1}
system: {engine_mode: lockstep, batching_method: fixed-batching, caching_spec: dense-kv-cache}
workload:
  vars: {num_requests: 1}
  id: "b_${num_requests}"
  count: "${num_requests}"
  prompt_len: 4
  output_len: 2
sweep:
  workload:
    num_requests: [1, 2]
""",
    )
    seen: list[BenchmarkCase] = []
    results = run_suite(
        tiny_model_config,
        torch.device("cpu"),
        tiny,
        on_case_progress=lambda _n, _total, case: seen.append(case),
    )
    assert [c.workload_profile.num_total_requests for c in seen] == [1, 2]
    assert [r.workload_profile.num_total_requests for r in results] == [1, 2]


def test_benchmark_case_and_suite_unification(tmp_path):
    profile = WorkloadProfile(
        workload_id="test_profile",
        prompt_source=SyntheticPrompts(prompt_lens=(16, 16, 16)),
        output_budgets=(8, 8, 8),
        arrival_ms=(0.0, 0.0, 0.0),
    )
    config = EngineConfig(
        kv_cache_config=DenseCacheConfig(),
        batching_method=BatchingMethod.FIXED,
        scheduler_config=SchedulerConfig(max_running_requests=3),
    )

    # 1. lockstep 缺省 max_running_requests 保持 None，scheduler 自动推导为
    #    num_total_requests
    case = BenchmarkCase(
        workload_profile=profile, batching_method=BatchingMethod.FIXED, engine="lockstep"
    )
    assert case.engine_config == EngineConfig(
        kv_cache_config=DenseCacheConfig(),
        batching_method=BatchingMethod.FIXED,
    )
    assert case.scheduler_config.max_running_requests is None
    assert case.key.max_running_requests is None
    assert case.workload_id == "test_profile"
    assert case.engine == "lockstep"

    default_sched_case = BenchmarkCase(
        workload_profile=profile,
        batching_method=BatchingMethod.FIXED,
        engine="scheduler",
    )
    assert default_sched_case.engine_config == config
    assert default_sched_case.scheduler_config.max_running_requests == 3
    assert default_sched_case.key.max_running_requests == 3

    # 2. 显式提供 max_running_requests
    scheduler_case = BenchmarkCase(
        workload_profile=profile,
        batching_method=BatchingMethod.FIXED,
        scheduler_config=SchedulerConfig(max_running_requests=2),
        engine="scheduler",
    )
    assert scheduler_case.scheduler_config.max_running_requests == 2
    assert scheduler_case.engine == "scheduler"

    # 3. BenchmarkSuite 实体容器从 Spec 装配与纯内存直接实例化
    spec_path = tmp_path / "generic-suite.yaml"
    spec_path.write_text(
        """name: generic-suite
execution: {warmup: 1, repeats: 2}
system: {engine_mode: lockstep, batching_method: fixed-batching, caching_spec: dense-kv-cache}
workload:
  id: "w3"
  count: 3
  prompt_len: 16
  output_len: 8
""",
        encoding="utf-8",
    )
    loaded = load_suite_spec(spec_path)
    suite = BenchmarkSuite.from_spec(loaded)
    assert suite.name == "generic-suite"
    assert suite.engine == "lockstep"
    assert len(suite) == 1
    assert isinstance(suite[0], BenchmarkCase)
    assert suite[0].scheduler_config.max_running_requests is None

    # BenchmarkSuite 纯内存直接实例化（零 Spec 依赖）
    pure_suite = BenchmarkSuite(
        name="pure-suite",
        engine="scheduler",
        cases=(scheduler_case,),
        warmup=1,
        repeats=3,
    )
    assert pure_suite.name == "pure-suite"
    assert pure_suite.engine == "scheduler"
    assert len(pure_suite) == 1
    assert pure_suite.warmup == 1
    assert pure_suite.repeats == 3
