"""bench suites 子命令、--spec 参数、lockstep --dry-run 与 suite JSON Schema 的单元测试
（CPU 可运行）。"""

import argparse
import json
from pathlib import Path

import pytest

from mini_infra.bench.paths import (
    ABLATION_RESULTS_DIR,
    BENCH_ARTIFACTS_DIR,
    RELEASE_RESULTS_DIR,
    REPO_ROOT,
)
from mini_infra.bench.spec import suite_json_schema
from mini_infra.cli import main
from mini_infra.cli.commands.bench.sweep import suite_output_path

_SCHEDULER_YAML = """
name: demo-spec
execution: {warmup: 0, repeats: 1, interleave: [batching_method]}
system:
  engine_mode: scheduler
  batching_method: fixed-batching
  caching_spec: dense-kv-cache
  scheduler_spec:
    max_running_requests: 4
sweep:
  system:
    batching_method: [fixed-batching, continuous-batching]
workload: {id: w, count: 2, prompt_len: 8, output_len: 4}
"""


def test_committed_json_schema_is_up_to_date():
    committed = json.loads(
        (BENCH_ARTIFACTS_DIR / "specs" / "suite.schema.json").read_text(encoding="utf-8")
    )
    assert committed == suite_json_schema(), (
        "运行 `mini-infra bench suites schema --output benchmarks/specs/suite.schema.json`"
    )


def test_json_schema_shape():
    schema = suite_json_schema()
    assert schema["required"] == ["name"]
    assert {
        "name",
        "extends",
        "system",
        "workload",
        "sweep",
        "slo",
        "comparison",
        "checks",
    } <= set(schema["properties"])
    assert (
        "WorkloadTemplate" not in schema["$defs"]
        and "RequestGroupSpec" in schema["$defs"]
        and "SloSpec" in schema["$defs"]
    )


def test_suites_list_and_show(capsys):
    assert main(["bench", "suites", "list"]) == 0
    out = capsys.readouterr().out
    assert (
        "dense-vs-paged-block-size" in out and "serial-vs-fixed-batch-throughput" in out
    )
    assert "category" in out and "ablation" in out and "serving" in out
    assert "_bases" not in out and "dense_vs_paged" not in out

    assert main(["bench", "suites", "list", "--engine", "lockstep"]) == 0
    out = capsys.readouterr().out
    assert "serial-vs-fixed-batch-throughput" in out and "dense-vs-paged" not in out

    assert main(["bench", "suites", "show", "dense-vs-paged-block-size"]) == 0
    out = capsys.readouterr().out
    assert "block_size:" in out and "共 5 个" in out
    assert "paged-kv-cache(block_size=64)+continuous-batching+mrr=8" in out

    assert (
        main(["bench", "suites", "show", "target-only-vs-speculative-draft-lengths"]) == 0
    )
    spec_out = capsys.readouterr().out
    assert "共 15 个" in spec_out and "speculative(draft-model,k=4)" in spec_out
    assert "<unbound>" not in spec_out


def test_suites_show_accepts_path_and_rejects_unknown(tmp_path, capsys):
    path = tmp_path / "demo-spec.yaml"
    path.write_text(_SCHEDULER_YAML, encoding="utf-8")
    assert main(["bench", "suites", "show", str(path)]) == 0
    assert "共 2 个" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="未知 suite"):
        main(["bench", "suites", "show", "nope"])


def test_suites_schema_stdout_and_file(tmp_path, capsys):
    assert main(["bench", "suites", "schema"]) == 0
    assert json.loads(capsys.readouterr().out) == suite_json_schema()
    out = tmp_path / "nested" / "schema.json"
    assert main(["bench", "suites", "schema", "--output", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == suite_json_schema()


def test_suite_and_spec_and_all_are_mutually_exclusive(tmp_path):
    spec = tmp_path / "demo-spec.yaml"
    for engine in ("scheduler", "lockstep"):
        base = ["bench", "sweep", "--engine", engine, "--tag", "t", "--dry-run"]
        with pytest.raises(SystemExit, match="必须且只能指定"):
            main(base)
        with pytest.raises(SystemExit, match="必须且只能指定"):
            main([*base, "--suite", "x", "--spec", str(spec)])
        with pytest.raises(SystemExit, match="必须且只能指定"):
            main([*base, "--suite", "x", "--all"])


def test_scheduler_suite_dry_run_with_spec(tmp_path, capsys):
    path = tmp_path / "demo-spec.yaml"
    path.write_text(_SCHEDULER_YAML, encoding="utf-8")
    assert (
        main(
            [
                "bench",
                "sweep",
                "--engine",
                "scheduler",
                "--tag",
                "dev",
                "--dry-run",
                "--spec",
                str(path),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "=== [Dry Run] Suite: demo-spec ===" in out and "suite=demo-spec" in out


def test_lockstep_suite_dry_run_uses_yaml_execution_defaults(capsys):
    argv = [
        "bench",
        "sweep",
        "--engine",
        "lockstep",
        "--tag",
        "dev",
        "--dry-run",
        "--suite",
        "uniform-vs-variable-prompt-padding",
    ]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "=== [Dry Run] Suite: uniform-vs-variable-prompt-padding ===" in out
    assert "共 2 个用例，每个 warmup=1 repeats=3" in out
    assert "prompt=16/32/64/128" in out

    assert main([*argv, "--warmup", "0", "--repeats", "5"]) == 0
    assert "warmup=0 repeats=5" in capsys.readouterr().out


def test_lockstep_suite_dry_run_with_spec(tmp_path, capsys):
    path = tmp_path / "demo-lockstep.yaml"
    path.write_text(
        "name: demo-lockstep\n"
        "system: {engine_mode: lockstep, batching_method: fixed-batching, caching_spec: dense-kv-cache}\n"
        "workload: {id: w, count: 2, prompt_len: 8, output_len: 4}\n",
        encoding="utf-8",
    )
    assert (
        main(
            [
                "bench",
                "sweep",
                "--engine",
                "lockstep",
                "--tag",
                "dev",
                "--dry-run",
                "--spec",
                str(path),
            ]
        )
        == 0
    )
    assert "Suite: demo-lockstep" in capsys.readouterr().out


def test_suite_output_path_routing(tmp_path):
    def ns(**kw):
        return argparse.Namespace(**{"output": None, "spec": None, "tag": "dev", **kw})

    kw = {"experimental": False}
    assert (
        suite_output_path(ns(), "lockstep", "s", "abc", **kw)
        == ABLATION_RESULTS_DIR / "lockstep" / "s" / "abc_dev.json"
    )
    assert (
        suite_output_path(ns(), "scheduler", "s", "abc", **kw)
        == ABLATION_RESULTS_DIR / "scheduler" / "s" / "abc_dev.json"
    )
    assert (
        suite_output_path(
            ns(tag="v0.16.0"),
            "scheduler",
            "concurrency-pareto-serving",
            "abc",
            experimental=False,
            category="serving",
        )
        == RELEASE_RESULTS_DIR / "v0.16.0" / "serving" / "concurrency-pareto-serving.json"
    )
    # --spec / --set 实验结果默认进入被 .gitignore 忽略的 tmp/，不污染受控 benchmarks/
    experimental = suite_output_path(
        ns(spec=Path("x.yaml")), "scheduler", "s", "abc", experimental=True
    )
    assert (
        experimental
        == REPO_ROOT / "tmp" / "results" / "ablation" / "scheduler" / "s" / "abc_dev.json"
    )
    exp_serving = suite_output_path(
        ns(tag="v0.16.0"),
        "scheduler",
        "arrival-rate-slo-sweep",
        "abc",
        experimental=True,
        category="serving",
    )
    assert (
        exp_serving
        == REPO_ROOT
        / "tmp"
        / "results"
        / "release"
        / "v0.16.0"
        / "serving"
        / "arrival-rate-slo-sweep.json"
    )
    explicit = tmp_path / "o.json"
    assert (
        suite_output_path(ns(output=explicit), "lockstep", "s", "abc", experimental=True)
        == explicit
    )


def test_committed_release_json_schema_is_up_to_date():
    from mini_infra.bench.spec import release_json_schema

    committed = json.loads(
        (BENCH_ARTIFACTS_DIR / "specs" / "release.schema.json").read_text(
            encoding="utf-8"
        )
    )
    hint = "运行 `mini-infra bench suites schema --kind release --output benchmarks/specs/release.schema.json` 重新生成"
    assert committed == release_json_schema(), hint
    assert set(committed["properties"]["scales"]["properties"]) == {
        "small",
        "medium",
        "large",
    }
    assert "required" not in committed and "RequestGroupSpec" in committed["$defs"]


def test_suites_schema_kind_release(capsys):
    from mini_infra.bench.spec import release_json_schema

    assert main(["bench", "suites", "schema", "--kind", "release"]) == 0
    assert json.loads(capsys.readouterr().out) == release_json_schema()


@pytest.mark.parametrize(
    ("suite_name", "expected_steps"),
    [
        ("concurrency-pareto-serving", "共 24 步"),
        ("chunked-prefill-vs-ragged-batch-pareto", "共 48 步"),
        ("arrival-rate-slo-sweep", "共 20 步"),
        ("kv-offloading-l1-eviction-l2-hit", "共 8 步"),
        ("kv-offloading-sync-vs-async-load", "共 8 步"),
        ("kv-offloading-preemption-capacity-pressure", "共 24 步"),
        ("kv-offloading-cpu-capacity-lru-sweep", "共 20 步"),
    ],
)
def test_pareto_and_qps_suites_dry_run(capsys, suite_name: str, expected_steps: str):
    assert (
        main(
            [
                "bench",
                "sweep",
                "--engine",
                "scheduler",
                "--tag",
                "dev",
                "--suite",
                suite_name,
                "--dry-run",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert f"=== [Dry Run] Suite: {suite_name} ===" in out
    assert expected_steps in out
