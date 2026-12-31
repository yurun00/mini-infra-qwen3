"""Stage 4 单元测试：互斥和类型工作负载（PromptSource / RequestGroupSpec /
WorkloadSpec）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from mini_infra.bench.cases import (
    BenchmarkCase,
    RequestGroup,
    SharedPrefix,
    SyntheticPrompts,
    TextPrompts,
    WorkloadProfile,
)
from mini_infra.bench.context import BenchmarkExecutionContext
from mini_infra.bench.correctness import CorrectnessReport
from mini_infra.bench.efficiency import HardwarePeakSpecs
from mini_infra.bench.result import load_benchmark_record
from mini_infra.bench.scheduler import run_case, run_suite
from mini_infra.bench.spec import load_suite_spec
from mini_infra.bench.spec.common.schema import (
    SyntheticRequestGroupSpec,
    TextRequestGroupSpec,
    WorkloadSpec,
)
from mini_infra.bench.spec.common.workload import (
    ResolvedWorkloadSpec,
    resolve_workload_body,
)
from mini_infra.bench.suite import load_benchmark_suite
from mini_infra.cli import build_parser
from mini_infra.cli.commands.bench import scheduler as sched_cmd
from mini_infra.cli.commands.bench.suite_runner import (
    execute_scheduler_suite,
    print_scheduler_dry_run,
)
from mini_infra.config import (
    BatchingMethod,
    DenseCacheConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    SpeculativeConfig,
)
from mini_infra.worker import open_resource_pool


class _FakeTokenizer:
    """确定性轻量 Tokenizer 替身：不同长度/内容的 Prompt 映射为不同 Token 序列。"""

    def __init__(self, vocab_size: int = 97) -> None:
        self.vocab_size = vocab_size
        self.calls: list[str] = []

    def encode_chat_prompt(self, prompt: str) -> list[int]:
        self.calls.append(prompt)
        n_tokens = max(3, min(12, len(prompt)))
        base = sum(ord(ch) for ch in prompt)
        return [((base + idx * 7) % (self.vocab_size - 2)) + 1 for idx in range(n_tokens)]


def test_prompt_source_sum_type_and_to_payload():
    # 1. TextPrompts 与 SyntheticPrompts 互斥建模，非法跨界字段在类型层面不可表达
    text_source = TextPrompts(prompts=("hello", "world wide"))
    assert text_source.kind == "text"
    assert text_source.num_requests == 2
    assert not hasattr(text_source, "shared_prefixes")
    assert not hasattr(text_source, "prompt_lens")

    p4 = SharedPrefix("shared", 4)
    synth_source = SyntheticPrompts(prompt_lens=(8, 16), shared_prefixes=(p4, p4))
    assert synth_source.kind == "synthetic"
    assert synth_source.num_requests == 2
    assert not hasattr(synth_source, "prompts")

    profile = WorkloadProfile(
        workload_id="nl",
        prompt_source=text_source,
        output_budgets=(4, 6),
        arrival_ms=(0.0, 1.5),
    )
    assert profile.num_total_requests == 2
    with pytest.raises(ValueError, match="tokenizer"):
        profile.to_payload(vocab_size=97)

    tok = _FakeTokenizer(vocab_size=97)
    reqs = profile.to_payload(vocab_size=97, tokenizer=tok)
    assert len(reqs) == 2
    assert tok.calls == ["hello", "world wide"]
    assert [r.prompt_len for r in reqs] == [5, 10]
    assert [r.max_new_tokens for r in reqs] == [4, 6]
    assert [r.arrival_ms for r in reqs] == [0.0, 1.5]

    # 2. 各自变体的边界校验
    with pytest.raises(ValueError, match="不能为空"):
        TextPrompts(prompts=())
    with pytest.raises(ValueError, match="非空字符串"):
        TextPrompts(prompts=("ok", "   "))
    with pytest.raises(ValueError, match="不能为空"):
        SyntheticPrompts(prompt_lens=())
    with pytest.raises(ValueError, match="必须大于 0"):
        SyntheticPrompts(prompt_lens=(4, 0))
    with pytest.raises(ValueError, match="不能大于 prompt_lens"):
        SyntheticPrompts(
            prompt_lens=(4, 8),
            shared_prefixes=(SharedPrefix("s", 5), SharedPrefix("s", 5)),
        )
    with pytest.raises(ValueError, match="output_budgets 长度"):
        WorkloadProfile(
            workload_id="bad_len",
            prompt_source=TextPrompts(prompts=("only one",)),
            output_budgets=(4, 4),
            arrival_ms=(0.0,),
        )


def test_request_group_and_workload_spec_sum_type_rules():
    # 1. TextRequestGroupSpec 的 count 可省略；SyntheticRequestGroupSpec 必填 count
    g_single_default = TextRequestGroupSpec.model_validate(
        {"prompts": "hi", "output_len": 8}
    )
    assert g_single_default.prompts == ["hi"]
    assert g_single_default.count is None
    assert g_single_default.effective_count == 1

    g_list_default = TextRequestGroupSpec.model_validate(
        {"prompts": ["first", "second"], "output_len": 8}
    )
    assert g_list_default.prompts == ["first", "second"]
    assert g_list_default.effective_count == 2

    # 单条或多条 prompt 均支持显式 count（循环广播 / 截断）
    g_broadcast = TextRequestGroupSpec.model_validate(
        {"count": 5, "prompts": ["first", "second"], "output_len": 8}
    )
    assert g_broadcast.effective_count == 5

    g_synth = SyntheticRequestGroupSpec.model_validate(
        {"count": 2, "prompt_len": 16, "output_len": 8}
    )
    assert g_synth.count == 2

    # 2. 互斥与长度/空白/类型校验（非法组合由 extra="forbid" 与必填字段直接拒绝）
    with pytest.raises(ValidationError):
        SyntheticRequestGroupSpec.model_validate(
            {"count": 2, "prompt_len": 8, "prompts": ["a", "b"], "output_len": 4}
        )
    with pytest.raises(ValidationError):
        TextRequestGroupSpec.model_validate(
            {"count": 2, "prompt_len": 8, "prompts": ["a", "b"], "output_len": 4}
        )
    with pytest.raises(ValidationError):
        SyntheticRequestGroupSpec.model_validate({"count": 2, "output_len": 4})
    with pytest.raises(ValidationError):
        SyntheticRequestGroupSpec.model_validate(
            {"prompt_len": 8, "output_len": 4}
        )  # Synthetic 缺少必填 count
    with pytest.raises(ValueError, match="output_len 显式列表长度 3 必须等于 count=2"):
        TextRequestGroupSpec.model_validate(
            {"prompts": ["a", "b"], "output_len": [4, 5, 6]}
        )
    with pytest.raises(ValueError, match="output_len 显式列表长度 2 必须等于 count=3"):
        TextRequestGroupSpec.model_validate(
            {"count": 3, "prompts": ["a", "b"], "output_len": [4, 5]}
        )
    with pytest.raises(ValueError, match="非空字符串"):
        TextRequestGroupSpec.model_validate({"prompts": ["ok", "  "], "output_len": 4})
    with pytest.raises(ValidationError):
        TextRequestGroupSpec.model_validate({"prompts": [123], "output_len": 4})

    # 3. WorkloadSpec 校验纯文本 / 纯合成组，并拒绝混用与 text + shared_prefix
    w_text = WorkloadSpec.model_validate(
        {"groups": [{"count": 2, "prompts": ["hello", "world"], "output_len": 4}]}
    )
    assert isinstance(w_text.groups[0], TextRequestGroupSpec)

    w_synth = WorkloadSpec.model_validate(
        {
            "groups": [
                {
                    "count": 2,
                    "prompt_len": 8,
                    "shared_prefix": {"id": "shared", "length": 4},
                    "output_len": 4,
                }
            ],
        }
    )
    assert isinstance(w_synth.groups[0], SyntheticRequestGroupSpec)
    assert w_synth.groups[0].shared_prefix is not None
    assert w_synth.groups[0].shared_prefix.length == 4

    with pytest.raises(ValidationError, match="不可混用"):
        WorkloadSpec.model_validate(
            {
                "groups": [
                    {"count": 1, "prompts": ["hello"], "output_len": 4},
                    {"count": 1, "prompt_len": 8, "output_len": 4},
                ]
            }
        )
    with pytest.raises(ValidationError):
        WorkloadSpec.model_validate(
            {
                "groups": [
                    {
                        "count": 1,
                        "prompts": ["hello"],
                        "shared_prefix": {"id": "s", "length": 4},
                        "output_len": 4,
                    }
                ],
            }
        )

    # 4. ResolvedWorkloadSpec 直接持有 PromptSource
    resolved_text = ResolvedWorkloadSpec(
        workload_id="w",
        prompt_source=TextPrompts(prompts=("hello",)),
        output_budgets=(4,),
        arrival_ms=(0.0,),
    )
    assert resolved_text.num_total_requests == 1
    assert isinstance(resolved_text.prompt_source, TextPrompts)


def test_resolve_workload_body_prompts_broadcast_groups_and_interpolation():
    # 覆盖：单条广播、省略 count、多条不整除循环截断、count < len(prompts) 截断与变量插值
    resolved = resolve_workload_body(
        "nl_${tag}",
        {
            "groups": [
                {
                    "name": "single_bc",
                    "count": 2,
                    "prompts": "${p_single}",
                    "output_len": 4,
                },
                {
                    "name": "default_count",
                    "prompts": "${p_pair}",
                    "output_len": "${out}",
                    "arrival_ms": {"interval": 2.0},
                },
                {
                    "name": "multi_bc_trunc",
                    "count": 5,
                    "prompts": "${p_pair}",
                    "output_len": 3,
                },
                {
                    "name": "short_trunc",
                    "count": 1,
                    "prompts": "${p_pair}",
                    "output_len": 3,
                },
            ]
        },
        {
            "tag": "demo",
            "p_single": "broadcast prompt",
            "p_pair": ["prompt alpha", "prompt beta"],
            "out": 6,
        },
        context="unit",
    )
    assert resolved.workload_id == "nl_demo"
    assert resolved.num_total_requests == 10
    assert resolved.prompt_source == TextPrompts(
        prompts=(
            "broadcast prompt",
            "broadcast prompt",
            "prompt alpha",
            "prompt beta",
            "prompt alpha",
            "prompt beta",
            "prompt alpha",
            "prompt beta",
            "prompt alpha",
            "prompt alpha",
        )
    )
    assert resolved.output_budgets == (4, 4, 6, 6, 3, 3, 3, 3, 3, 3)
    assert resolved.arrival_ms == (0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert resolved.request_groups == (
        RequestGroup("single_bc", 0, 2),
        RequestGroup("default_count", 2, 4),
        RequestGroup("multi_bc_trunc", 4, 9),
        RequestGroup("short_trunc", 9, 10),
    )
    profile = resolved.to_profile()
    assert profile.prompt_source == resolved.prompt_source


def test_lockstep_suite_rejects_prompts(tmp_path: Path):
    spec_path = tmp_path / "lockstep-prompts.yaml"
    spec_path.write_text(
        """name: lockstep-prompts
system:
  engine_mode: lockstep
  batching_method: fixed-batching
  caching_spec: dense-kv-cache
workload:
  id: nl_lockstep
  count: 2
  prompts: ["hello", "world"]
  output_len: 4
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="lockstep suite 不支持自然语言 prompts"):
        load_suite_spec(spec_path)


def test_run_case_prompts_paged_and_dense_cpu_end_to_end(diverse_model_config):
    tok = _FakeTokenizer(vocab_size=diverse_model_config.vocab_size)
    profile = WorkloadProfile(
        workload_id="nl_case",
        prompt_source=TextPrompts(prompts=("abc", "abcdefgh")),
        output_budgets=(4, 5),
        arrival_ms=(0.0, 0.0),
    )
    paged_case = BenchmarkCase(
        workload_profile=profile,
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=4),
        scheduler_config=SchedulerConfig(
            max_running_requests=2,
            batching_policy=RaggedBatchConfig(token_budget=32),
        ),
        suite_name="custom",
        engine="scheduler",
    )
    dense_case = BenchmarkCase(
        workload_profile=profile,
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=DenseCacheConfig(),
        scheduler_config=SchedulerConfig(max_running_requests=2),
        suite_name="custom",
        engine="scheduler",
    )
    with open_resource_pool():
        paged_res = run_case(
            model_config=diverse_model_config,
            device=torch.device("cpu"),
            case=paged_case,
            warmup=0,
            repeats=1,
            tokenizer=tok,
        )
        dense_res = run_case(
            model_config=diverse_model_config,
            device=torch.device("cpu"),
            case=dense_case,
            warmup=0,
            repeats=1,
            tokenizer=tok,
        )

    for res in (paged_res, dense_res):
        # workload 保持原始输入 TextPrompts 不可变，实测长度记录于结果层 res.prompt_lens
        assert res.workload_profile == profile
        assert res.prompt_lens == (3, 8)
        rec = res.to_record_dict()
        assert rec["prompts"] == ["abc", "abcdefgh"]
        assert rec["prompt_len"] == [3, 8]


def test_bench_scheduler_case_cli_prompts_validation_and_e2e_on_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    diverse_model_config,
    small_draft_model_config,
):
    parser = build_parser()

    # 1. --prompts 与 --prompt-lens 互斥
    args_conflict = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "dev",
            "--prompts",
            "hello",
            "--prompt-lens",
            "8",
        ]
    )
    with pytest.raises(ValueError, match="不能同时指定"):
        sched_cmd.handle_case(args_conflict)

    # 2. --prompts 拒绝空白字符串
    args_blank = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "dev",
            "--prompts",
            "ok",
            "   ",
        ]
    )
    with pytest.raises(ValueError, match="非空字符串"):
        sched_cmd.handle_case(args_blank)

    # 3. 端到端 CPU 运行（含 Speculative + 自然语言 --prompts）并校验落盘 JSON Schema
    tok = _FakeTokenizer(vocab_size=diverse_model_config.vocab_size)
    monkeypatch.setattr(sched_cmd, "require_cuda", lambda: torch.device("cpu"))
    monkeypatch.setattr(sched_cmd, "Qwen3Tokenizer", lambda _dir: tok)
    monkeypatch.setattr(
        sched_cmd,
        "gpu_info",
        lambda _dev: {"gpu": "CPU", "torch": torch.__version__},
    )

    out_path = tmp_path / "nl_spec_case.json"
    args = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "nl-spec",
            "--model",
            diverse_model_config.model,
            "--draft-model",
            small_draft_model_config.model,
            "--dtype",
            "float32",
            "--caching-method",
            "paged-kv-cache",
            "--batching-method",
            "continuous-batching",
            "--batching-policy",
            "ragged-batch",
            "--block-size",
            "4",
            "--token-budget",
            "64",
            "--num-speculative-tokens",
            "3",
            "--max-running-requests",
            "2",
            "--prompts",
            "short",
            "longer natural prompt",
            "--output-budget",
            "5",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--output",
            str(out_path),
        ]
    )
    assert sched_cmd.handle_case(args) == 0
    rec = load_benchmark_record(out_path, require_single_case=True)
    case_rec = rec.cases[0]
    assert case_rec.prompts == ["short", "longer natural prompt"]
    assert case_rec.prompt_len == [5, 12]
    assert case_rec.num_total_requests == 2
    assert case_rec.speculative_metrics is not None


def test_custom_prompts_yaml_suite_dry_run_and_execute_on_cpu(
    tmp_path: Path,
    diverse_model_config,
):
    spec_path = tmp_path / "nl-custom-suite.yaml"
    spec_path.write_text(
        """name: nl-custom-suite
description: 自定义自然语言 prompts 套件端到端验证
execution:
  warmup: 0
  repeats: 1
system:
  engine_mode: scheduler
  batching_method: continuous-batching
  caching_spec:
    kind: paged-kv-cache
    block_size: 4
  scheduler_spec:
    max_running_requests: 2
    batching_policy:
      kind: ragged-batch
      token_budget: 64
workload:
  vars:
    out: 4
  id: nl_pair
  prompts:
    - "alpha"
    - "beta gamma"
  output_len: "${out}"
sweep:
  system:
    scheduler_spec:
      - max_running_requests: 1
      - max_running_requests: 2
""",
        encoding="utf-8",
    )
    suite = load_benchmark_suite(spec_path, expected_engine="scheduler")
    assert len(suite) == 2
    assert suite[0].workload_profile.prompt_source == TextPrompts(
        prompts=("alpha", "beta gamma")
    )

    # 1. --dry-run 不依赖 tokenizer 或 GPU
    parser = build_parser()
    dry_args = parser.parse_args(
        [
            "bench",
            "sweep",
            "--engine",
            "scheduler",
            "--tag",
            "nl-dry",
            "--spec",
            str(spec_path),
            "--dry-run",
        ]
    )
    print_scheduler_dry_run(dry_args, suite)

    # 2. run_suite 仅对同一 workload_id 编码一次并产出结果层实测 prompt_lens
    tok = _FakeTokenizer(vocab_size=diverse_model_config.vocab_size)
    with open_resource_pool():
        results = run_suite(
            model_config=diverse_model_config,
            device=torch.device("cpu"),
            suite=suite,
            tokenizer=tok,
        )
    assert len(results) == 2
    assert tok.calls == ["alpha", "beta gamma"]
    for res in results:
        assert res.workload_profile.prompt_source == TextPrompts(
            prompts=("alpha", "beta gamma")
        )
        assert res.prompt_lens == (5, 10)

    # 3. execute_scheduler_suite 透传 ctx.tokenizer 并落盘合法 JSON
    tok_exec = _FakeTokenizer(vocab_size=diverse_model_config.vocab_size)
    out_path = tmp_path / "nl_suite_out.json"
    exec_args = parser.parse_args(
        [
            "bench",
            "sweep",
            "--engine",
            "scheduler",
            "--tag",
            "nl-suite",
            "--spec",
            str(spec_path),
            "--output",
            str(out_path),
        ]
    )
    with open_resource_pool() as pool:
        ctx = BenchmarkExecutionContext(
            model_config=diverse_model_config,
            tokenizer=tok_exec,
            device=torch.device("cpu"),
            env={"gpu": "CPU", "torch": torch.__version__},
            peaks=HardwarePeakSpecs(bandwidth_gbs=None, tflops=None),
            cost=None,
            git={"commit": "abc1234", "branch": "main", "dirty": False, "message": ""},
            correctness_cache={
                cfg: CorrectnessReport(checked=True, passed=True, match_ratio=1.0)
                for cfg in suite.engine_configs()
            },
            resource_pool=pool,
        )
        summary = execute_scheduler_suite(ctx, exec_args, suite, out_path)

    assert summary.num_cases == 2
    saved_rec = load_benchmark_record(out_path)
    assert len(saved_rec.cases) == 2
    for case_rec in saved_rec.cases:
        assert case_rec.prompts == ["alpha", "beta gamma"]
        assert case_rec.prompt_len == [5, 10]
    raw_json = json.loads(out_path.read_text(encoding="utf-8"))
    assert raw_json["cases"][0]["prompts"] == ["alpha", "beta gamma"]

    # 4. 合成工作负载落盘不写出 prompts 字段（向后兼容）
    synth_case = BenchmarkCase(
        workload_profile=WorkloadProfile(
            workload_id="synth",
            prompt_source=SyntheticPrompts(prompt_lens=(4,)),
            output_budgets=(3,),
            arrival_ms=(0.0,),
        ),
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=4),
        scheduler_config=SchedulerConfig(
            max_running_requests=1,
            batching_policy=RaggedBatchConfig(token_budget=32),
        ),
        speculative_config=SpeculativeConfig(2, model=diverse_model_config.model),
        engine="scheduler",
    )
    with open_resource_pool():
        synth_res = run_case(
            model_config=diverse_model_config,
            device=torch.device("cpu"),
            case=synth_case,
            warmup=0,
            repeats=1,
        )
    assert "prompts" not in synth_res.to_record_dict()
