"""Stage 2 单元测试：受控自然语言 JSONL 语料加载、seed 无放回抽样与 CLI --prompts-file
（纯 CPU）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from mini_infra.bench.cases import TextPrompts, load_prompts_jsonl
from mini_infra.bench.correctness import CorrectnessReport
from mini_infra.bench.paths import SPECS_DIR
from mini_infra.bench.spec import load_suite_spec
from mini_infra.bench.spec.common.schema import (
    PromptsFileRequestGroupSpec,
    WorkloadSpec,
)
from mini_infra.bench.spec.common.workload import resolve_workload_body
from mini_infra.cli import build_parser
from mini_infra.cli.commands.bench import scheduler as sched_cmd


def _write_jsonl(path: Path, prompts: list[str]) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for i, p in enumerate(prompts):
            f.write(json.dumps({"id": f"p_{i}", "prompt": p}, ensure_ascii=False) + "\n")
    return path


def test_builtin_release_corpora_are_valid_jsonl():
    corpora_dir = SPECS_DIR / "release" / "corpora"
    for scale, expected_count in (("small", 32), ("medium", 64), ("large", 96)):
        path = corpora_dir / f"scheduler_{scale}.jsonl"
        prompts = load_prompts_jsonl(path)
        assert len(prompts) == expected_count
        assert len(set(prompts)) == expected_count


def test_load_prompts_jsonl_validation(tmp_path):
    with pytest.raises(FileNotFoundError, match="prompts_file 不存在"):
        load_prompts_jsonl(tmp_path / "missing.jsonl")

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="不包含任何有效提示词"):
        load_prompts_jsonl(empty)

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="不是合法 JSON"):
        load_prompts_jsonl(bad_json)

    blank_prompt = tmp_path / "blank.jsonl"
    blank_prompt.write_text('{"prompt": "   "}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="不能为空白字符串"):
        load_prompts_jsonl(blank_prompt)


def test_prompts_file_spec_sampling_and_determinism(tmp_path):
    corpus = _write_jsonl(
        tmp_path / "pool.jsonl", [f"Prompt number {i}" for i in range(10)]
    )

    # 1. random_without_replacement 缺少 seed 报错
    with pytest.raises(ValueError, match="必须提供 workload.seed"):
        WorkloadSpec.model_validate(
            {
                "groups": [
                    {
                        "prompts_file": str(corpus),
                        "count": 4,
                        "sampling": "random_without_replacement",
                        "output_len": 8,
                    }
                ]
            }
        )

    # 2. 不可与 synthetic prompt_len 混用
    with pytest.raises(ValueError, match="不可混用"):
        WorkloadSpec.model_validate(
            {
                "groups": [
                    {"prompts_file": str(corpus), "count": 2, "output_len": 4},
                    {"count": 2, "prompt_len": 8, "output_len": 4},
                ]
            }
        )

    # 3. 相对路径解析 + seed 确定性 + 跨 seed 差异 + 无放回
    body = {
        "prompts_file": "pool.jsonl",
        "count": 5,
        "sampling": "random_without_replacement",
        "output_len": {"log_uniform": {"min": 4, "max": 12}},
        "seed": 42,
        "seed_salt": 100,
    }
    w1 = resolve_workload_body("w", body, {}, "test", base_dir=tmp_path)
    w2 = resolve_workload_body("w", body, {}, "test", base_dir=tmp_path)
    w_other = resolve_workload_body(
        "w", {**body, "seed": 43}, {}, "test", base_dir=tmp_path
    )
    assert w1 == w2
    assert isinstance(w1.prompt_source, TextPrompts)
    assert isinstance(w_other.prompt_source, TextPrompts)
    assert w1.prompt_source.source_file == corpus.resolve()
    assert len(w1.prompt_source.source_indices) == 5
    assert len(set(w1.prompt_source.source_indices)) == 5
    assert w1.prompt_source.prompts != w_other.prompt_source.prompts

    # 4. count 超出池大小报错
    with pytest.raises(ValueError, match="超过语料池大小"):
        resolve_workload_body("w", {**body, "count": 11}, {}, "test", base_dir=tmp_path)

    # 5. sequential 模式可缺省 count（全量读取）
    w_seq = resolve_workload_body(
        "w_seq",
        {"prompts_file": "pool.jsonl", "output_len": 4},
        {},
        "test",
        base_dir=tmp_path,
    )
    assert isinstance(w_seq.prompt_source, TextPrompts)
    assert w_seq.num_total_requests == 10
    assert w_seq.prompt_source.source_indices == tuple(range(10))
    assert (
        PromptsFileRequestGroupSpec.model_validate(
            {"prompts_file": "pool.jsonl", "output_len": 4}
        ).sampling
        == "sequential"
    )


def test_suite_spec_resolves_prompts_file_relative_to_yaml(tmp_path):
    sub = tmp_path / "corpora"
    sub.mkdir()
    _write_jsonl(sub / "demo.jsonl", ["alpha prompt", "beta prompt", "gamma prompt"])
    yaml_path = tmp_path / "demo-corpus.yaml"
    yaml_path.write_text(
        """name: demo-corpus
system:
  engine_mode: scheduler
  batching_method: continuous-batching
  caching_spec: dense-kv-cache
  scheduler_spec: {max_running_requests: 2}
workload:
  id: w
  prompts_file: corpora/demo.jsonl
  count: 2
  sampling: random_without_replacement
  seed: 7
  output_len: 4
""",
        encoding="utf-8",
    )
    loaded = load_suite_spec(yaml_path)
    src = loaded.cases[0].workload.prompt_source
    assert isinstance(src, TextPrompts)
    assert src.source_file == (sub / "demo.jsonl").resolve()
    assert len(src.prompts) == 2


def test_scheduler_case_cli_prompts_file_and_indices(
    tmp_path, monkeypatch, tiny_model_config
):
    corpus = _write_jsonl(
        tmp_path / "c.jsonl", ["first text", "second text", "third text"]
    )

    class _StubTok:
        def encode_chat_prompt(self, text: str) -> list[int]:
            return [1 + (b % 30) for b in text.encode("utf-8")[:6]]

    monkeypatch.setattr(sched_cmd, "require_cuda", lambda: torch.device("cpu"))
    monkeypatch.setattr(sched_cmd, "Qwen3Tokenizer", lambda _dir: _StubTok())
    monkeypatch.setattr(
        sched_cmd,
        "check_correctness",
        lambda *a, **kw: CorrectnessReport(checked=True, passed=True, match_ratio=1.0),
    )
    monkeypatch.setattr(
        sched_cmd, "gpu_info", lambda _dev: {"gpu": "CPU", "torch": torch.__version__}
    )

    out_path = tmp_path / "out.json"
    parser = build_parser()
    args = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--model",
            tiny_model_config.model,
            "--tag",
            "dev",
            "--prompts-file",
            str(corpus),
            "--prompt-indices",
            "2",
            "0",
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
    assert sched_cmd.handle_case(args) == 0
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["cases"][0]["prompts"] == ["third text", "first text"]

    # 互斥与越界校验
    bad_args = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--model",
            tiny_model_config.model,
            "--tag",
            "dev",
            "--prompts-file",
            str(corpus),
            "--prompts",
            "hi",
        ]
    )
    with pytest.raises(ValueError, match="互斥"):
        sched_cmd.handle_case(bad_args)

    oob_args = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--model",
            tiny_model_config.model,
            "--tag",
            "dev",
            "--prompts-file",
            str(corpus),
            "--prompt-indices",
            "9",
        ]
    )
    with pytest.raises(ValueError, match="越界下标"):
        sched_cmd.handle_case(oob_args)


def test_release_cli_speculative_model_args_and_prompts_file_forwarding(tmp_path):
    from mini_infra.bench.cases import WorkloadProfile
    from mini_infra.cli.commands.bench.release import (
        _build_scheduler_case_cmd,
        _plan_release_steps,
    )
    from mini_infra.config import (
        BatchingMethod,
        EngineConfig,
        PagedCacheConfig,
        RaggedBatchConfig,
        SchedulerConfig,
        SpeculativeConfig,
    )

    corpus = _write_jsonl(tmp_path / "r.jsonl", ["prompt a", "prompt b", "prompt c"])
    wl = WorkloadProfile(
        workload_id="scheduler_small",
        prompt_source=TextPrompts(
            prompts=("prompt c", "prompt a"),
            source_file=corpus.resolve(),
            source_indices=(2, 0),
        ),
        output_budgets=(16, 24),
        arrival_ms=(0.0, 50.0),
    )
    cfg = EngineConfig(
        PagedCacheConfig(block_size=16, is_prefix_caching_enabled=True),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=16, batching_policy=RaggedBatchConfig(512)
        ),
        attention_backend="flash",
        speculative_config=SpeculativeConfig(4, model="Qwen/Qwen3-0.6B"),
    )
    cmd = _build_scheduler_case_cmd(
        wl,
        tag="v0.15.0",
        release_feature="speculative decoding",
        config=cfg,
        max_running_requests=16,
        model="Qwen/Qwen3-4B",
        dtype="float16",
    )
    assert "--prompts-file" in cmd
    assert "--prompt-indices" in cmd
    assert "--prompts" not in cmd
    assert "--model" in cmd and "Qwen/Qwen3-4B" in cmd
    assert "--dtype" in cmd and "float16" in cmd
    assert "--num-speculative-tokens" in cmd and "4" in cmd
    assert "--draft-model" in cmd and "Qwen/Qwen3-0.6B" in cmd

    parser = build_parser()
    rel_args = parser.parse_args(
        [
            "bench",
            "release",
            "--engine",
            "scheduler",
            "--tag",
            "v0.15.0",
            "--release-feature",
            "speculative decoding",
            "--model",
            "Qwen/Qwen3-4B",
            "--dtype",
            "float16",
            "--caching-method",
            "paged-kv-cache",
            "--prefix-caching",
            "enabled",
            "--batching-policy",
            "ragged-batch",
            "--token-budget",
            "512",
            "--attention-backend",
            "flash",
            "--cudagraph-mode",
            "full-and-piecewise",
            "--num-speculative-tokens",
            "4",
            "--draft-model",
            "Qwen/Qwen3-0.6B",
            "--skip-regression",
            "--dry-run",
        ]
    )
    steps = _plan_release_steps(rel_args)
    assert len(steps) == 8  # 3 scales + plot history + 2 serving sweep + 2 plot serving
    assert "--num-speculative-tokens" in steps[0].cmd
    assert "Qwen/Qwen3-4B" in steps[0].cmd
    # Serving sweep 同步透传模型、精度与完整 speculative_spec 覆写
    serving_sweep_steps = [s for s in steps if "sweep" in s.cmd]
    assert len(serving_sweep_steps) == 2
    for step in serving_sweep_steps:
        assert "--model" in step.cmd and "Qwen/Qwen3-4B" in step.cmd
        assert "--dtype" in step.cmd and "float16" in step.cmd
        assert any('"draft_model":"Qwen/Qwen3-0.6B"' in tok for tok in step.cmd)

    bad_lockstep = parser.parse_args(
        [
            "bench",
            "release",
            "--engine",
            "lockstep",
            "--tag",
            "v_bad",
            "--release-feature",
            "bad",
            "--num-speculative-tokens",
            "4",
            "--draft-model",
            "Qwen/Qwen3-0.6B",
        ]
    )
    with pytest.raises(ValueError, match="lockstep 引擎不支持"):
        _plan_release_steps(bad_lockstep)


def _make_minimal_scheduler_record(
    tag: str,
    engine_config: str,
    makespan_ms: float,
    decode_tpot_ms: float,
    correctness: dict[str, object],
) -> dict[str, object]:
    def dist(val: float) -> dict[str, float]:
        return {
            "median": val,
            "mean": val,
            "std": 0.1,
            "min": val,
            "p90": val,
            "p95": val,
            "p99": val,
            "max": val,
        }

    return {
        "schema_version": 1,
        "engine": "scheduler",
        "tag": tag,
        "release_feature": tag,
        "engine_config": engine_config,
        "timestamp": "2026-12-25T10:00:00+0000",
        "git": {"commit": "abc1234", "branch": "main", "dirty": False},
        "env": {"gpu": "Test GPU"},
        "peak_specs": {"bandwidth_gbs": None, "tflops": None},
        "model": {
            "model": "Qwen/Qwen3-4B",
            "dtype": "float16",
            "vocab_size": 151936,
            "hidden_size": 2560,
            "intermediate_size": 9728,
            "num_hidden_layers": 36,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "tie_word_embeddings": True,
        },
        "config": {"warmup": 1, "repeats": 3, "model": "Qwen/Qwen3-4B"},
        "correctness": correctness,
        "cases": [
            {
                "workload_id": "scheduler_medium",
                "engine_config": engine_config,
                "num_total_requests": 4,
                "prompt_len": [64, 96, 128, 160],
                "max_new_tokens": [32, 32, 32, 32],
                "repeats": 3,
                "warmup": 1,
                "scale": "medium",
                "seed": 42,
                "max_running_requests": 4,
                "arrival_times_ms": [0.0, 0.0, 10.0, 20.0],
                "e2e_wall_ms": dist(makespan_ms),
                "e2e_model_ms": dist(makespan_ms * 0.9),
                "throughput_tok_s": dist(128.0 / (makespan_ms / 1000.0)),
                "throughput_req_s": dist(4.0 / (makespan_ms / 1000.0)),
                "memory": {
                    "baseline_allocated_mb": 8000.0,
                    "peak_allocated_mb": 10000.0,
                    "dynamic_peak_mb": 2000.0,
                    "peak_reserved_mb": 10500.0,
                    "fragmentation_mb": 500.0,
                    "kv_cache": {
                        "peak_live_kv_cache_mb": 120.0,
                        "peak_kv_cache_pool_mb": 256.0,
                    },
                },
                "schedule": {
                    "request_count": 4,
                    "max_running_requests": 4,
                    "makespan_ms": dist(makespan_ms),
                    "busy_ms": dist(makespan_ms),
                    "cache_management_ms": dist(5.0),
                    "cache_management_fraction": dist(0.01),
                    "queue_ms_p50": dist(0.0),
                    "queue_ms_p95": dist(1.0),
                    "ttft_ms_p50": dist(40.0),
                    "ttft_ms_p95": dist(45.0),
                    "end_to_end_ms_p50": dist(makespan_ms),
                    "end_to_end_ms_p95": dist(makespan_ms),
                    "decode_tpot_ms_p50": dist(decode_tpot_ms),
                    "decode_tpot_ms_p95": dist(decode_tpot_ms),
                    "itl_ms_p50": dist(decode_tpot_ms),
                    "itl_ms_p95": dist(decode_tpot_ms),
                    "itl_ms_max": dist(decode_tpot_ms * 1.2),
                },
            }
        ],
    }


def test_plot_history_handles_mixed_none_correctness_and_decode_tpot(tmp_path):
    from mini_infra.bench.plotting.history import plot_evolution_and_scaling
    from mini_infra.bench.plotting.report import markdown_table
    from mini_infra.bench.result import validate_benchmark_record

    d1 = _make_minimal_scheduler_record(
        "baseline",
        "dense-kv-cache+fixed-batching+mrr=16",
        2000.0,
        20.0,
        {
            "checked": False,
            "passed": None,
            "match_ratio": None,
            "updated_golden": False,
        },
    )
    d2 = _make_minimal_scheduler_record(
        "v0.15.0",
        "paged-kv-cache(block_size=16,prefix_caching)+continuous-batching+mrr=16+ragged-batch(token_budget=512)+flash-attention+cuda-graph(full-and-piecewise)+speculative(draft-model,k=4)",
        1000.0,
        10.0,
        {
            "checked": True,
            "passed": True,
            "match_ratio": 1.0,
            "updated_golden": False,
        },
    )

    r1 = validate_benchmark_record(d1, require_single_case=True)
    r2 = validate_benchmark_record(d2, require_single_case=True)
    md = markdown_table([r1, r2], r1)
    assert "TPOT P50 (ms)" in md
    assert "10.00 (2.00x)" in md
    assert "| — |" in md
    assert "| ✅ |" in md

    out_png = tmp_path / "evo_mixed.png"
    plot_evolution_and_scaling([r1, r2], r1, out_png)
    assert out_png.exists()


def test_prompt_source_from_parts_and_mixed_rejection(tmp_path):
    from mini_infra.bench.cases import SharedPrefix, SyntheticPrompts
    from mini_infra.bench.spec.common.workload import _build_prompt_source

    p4 = SharedPrefix("shared", 4)
    syn = SyntheticPrompts.from_parts(
        [
            SyntheticPrompts((8, 16), shared_prefixes=(p4, p4)),
            SyntheticPrompts((32,), shared_prefixes=(p4,)),
        ]
    )
    assert syn == SyntheticPrompts(prompt_lens=(8, 16, 32), shared_prefixes=(p4, p4, p4))
    syn_mixed_prefix = SyntheticPrompts.from_parts(
        [
            SyntheticPrompts((8, 16), shared_prefixes=(p4, p4)),
            SyntheticPrompts((32,)),
        ]
    )
    assert syn_mixed_prefix == SyntheticPrompts(
        prompt_lens=(8, 16, 32), shared_prefixes=(p4, p4, None)
    )
    assert SyntheticPrompts.from_parts(
        [SyntheticPrompts((8, 16)), SyntheticPrompts((32,))]
    ) == SyntheticPrompts(prompt_lens=(8, 16, 32))
    with pytest.raises(ValueError, match="至少需要一个分片"):
        SyntheticPrompts.from_parts([])

    corpus = _write_jsonl(tmp_path / "p.jsonl", ["p0", "p1"])
    single_file_part = TextPrompts(
        prompts=("p1", "p0"), source_file=corpus, source_indices=(1, 0)
    )
    assert TextPrompts.from_parts([single_file_part]) is single_file_part
    merged_text = TextPrompts.from_parts([single_file_part, TextPrompts(("p2",))])
    assert merged_text == TextPrompts(prompts=("p1", "p0", "p2"))
    assert merged_text.source_file is None
    assert merged_text.source_indices == ()
    with pytest.raises(ValueError, match="至少需要一个分片"):
        TextPrompts.from_parts([])

    with pytest.raises(ValueError, match="不可混用"):
        _build_prompt_source([SyntheticPrompts((8,)), TextPrompts(("hi",))])
