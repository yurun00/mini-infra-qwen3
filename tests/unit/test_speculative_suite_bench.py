"""Stage 5 单元测试：复合 speculative_spec 扫描、sweep Draft 绑定与 chapter_11 主实验套件
（纯 CPU）。"""

from __future__ import annotations

import json
from pathlib import Path

import pydantic
import pytest
import torch

from mini_infra.bench.cases import (
    CaseDimension,
    CaseKey,
    TextPrompts,
)
from mini_infra.bench.comparison import (
    Comparison,
    ComparisonResult,
    MetricKind,
    compute_comparisons,
)
from mini_infra.bench.context import BenchmarkExecutionContext
from mini_infra.bench.correctness import CorrectnessReport
from mini_infra.bench.efficiency import HardwarePeakSpecs, ModelCostProfile
from mini_infra.bench.result import load_benchmark_record
from mini_infra.bench.scheduler.plan import build_scheduler_run_plan
from mini_infra.bench.scheduler.run_suite import run_suite
from mini_infra.bench.spec import (
    SpeculativeSpec,
    SuiteSpec,
    get_suite_spec,
    load_suite_spec,
)
from mini_infra.bench.spec.suite.schema import ComparisonSpec
from mini_infra.bench.suite import (
    BenchmarkSuite,
    get_benchmark_suite,
    load_benchmark_suite,
)
from mini_infra.cli import build_parser, main
from mini_infra.cli.commands.bench import sweep as sweep_cmd
from mini_infra.cli.commands.bench.suite_runner import execute_scheduler_suite
from mini_infra.config import (
    BatchingMethod,
    SpeculativeConfig,
)
from mini_infra.model import Qwen3Config, Qwen3ForCausalLM
from mini_infra.verification.smoke import save_model_dir
from mini_infra.worker import open_resource_pool


class _FakeTokenizer:
    """确定性轻量 Tokenizer 替身：不同 Prompt 映射为不同的合法 Token ID 序列。"""

    def __init__(self, vocab_size: int = 97) -> None:
        self.vocab_size = vocab_size

    def encode_chat_prompt(self, prompt: str) -> list[int]:
        n_tokens = max(3, min(10, len(prompt)))
        base = sum(ord(ch) for ch in prompt)
        return [((base + idx * 7) % (self.vocab_size - 2)) + 1 for idx in range(n_tokens)]


def test_speculative_spec_validation_and_inheritance():
    base = SpeculativeSpec.model_validate(
        {
            "num_speculative_tokens": 4,
            "draft_model": "Qwen/Qwen3-0.6B",
            "draft_revision": "rev-base",
        }
    )
    assert base.speculative_config == SpeculativeConfig(
        4, method="draft-model", model="Qwen/Qwen3-0.6B", revision="rev-base"
    )

    # 仅覆盖 k：继承 base 的 draft_model 与 draft_revision
    only_k = SpeculativeSpec.model_validate({"num_speculative_tokens": 2})
    inherited_k = only_k.inherit_from(base)
    assert inherited_k == SpeculativeSpec(
        num_speculative_tokens=2,
        draft_model="Qwen/Qwen3-0.6B",
        draft_revision="rev-base",
    )

    # 覆盖为不同 draft_model 且未提供 draft_revision：继承 k，不跨模型串用 revision
    other_draft = SpeculativeSpec.model_validate({"draft_model": "Qwen/Qwen3-1.7B"})
    inherited_other = other_draft.inherit_from(base)
    assert inherited_other == SpeculativeSpec(
        num_speculative_tokens=4,
        draft_model="Qwen/Qwen3-1.7B",
        draft_revision=None,
    )

    # 同 draft_model 时仍继承 base.draft_revision
    same_draft = SpeculativeSpec.model_validate(
        {"num_speculative_tokens": 8, "draft_model": "Qwen/Qwen3-0.6B"}
    )
    assert same_draft.inherit_from(base).draft_revision == "rev-base"

    # 仅覆盖 draft_revision：继承 base 的 k 与 draft_model
    only_rev = SpeculativeSpec.model_validate({"draft_revision": "rev-override"})
    assert only_rev.inherit_from(base) == SpeculativeSpec(
        num_speculative_tokens=4,
        draft_model="Qwen/Qwen3-0.6B",
        draft_revision="rev-override",
    )

    # 非法输入校验
    with pytest.raises(pydantic.ValidationError):
        SpeculativeSpec.model_validate({"num_speculative_tokens": 0})
    with pytest.raises(pydantic.ValidationError):
        SpeculativeSpec.model_validate({"num_speculative_tokens": 2, "draft_model": "  "})
    with pytest.raises(ValueError, match="同时指定 draft_model"):
        _ = SpeculativeSpec.model_validate(
            {"num_speculative_tokens": 2, "draft_revision": "rev-only"}
        ).speculative_config
    with pytest.raises(ValueError, match="必须提供 draft_model"):
        _ = SpeculativeSpec.model_validate(
            {"num_speculative_tokens": 2}
        ).speculative_config
    missing_k = SpeculativeSpec.model_validate({"draft_model": "Qwen/Qwen3-0.6B"})
    with pytest.raises(ValueError, match="必须提供 num_speculative_tokens"):
        _ = missing_k.speculative_config


@pytest.mark.parametrize(
    ("override_system", "override_sweep", "match"),
    [
        (
            {
                "engine_mode": "lockstep",
                "batching_method": "fixed-batching",
                "caching_spec": "dense-kv-cache",
                "speculative_spec": {"num_speculative_tokens": 2},
            },
            {},
            "lockstep suite 不支持 speculative_spec",
        ),
        (
            {
                "engine_mode": "scheduler",
                "batching_method": "continuous-batching",
                "caching_spec": "dense-kv-cache",
                "scheduler_spec": {
                    "max_running_requests": 1,
                    "batching_policy": {"kind": "token-budget", "token_budget": 64},
                },
                "speculative_spec": {"num_speculative_tokens": 2},
            },
            {},
            "paged-kv-cache",
        ),
        (
            {
                "engine_mode": "scheduler",
                "batching_method": "fixed-batching",
                "caching_spec": {"kind": "paged-kv-cache", "block_size": 16},
                "scheduler_spec": {"max_running_requests": 1},
                "speculative_spec": {"num_speculative_tokens": 2},
            },
            {},
            "continuous-batching",
        ),
        (
            {
                "engine_mode": "scheduler",
                "batching_method": "continuous-batching",
                "caching_spec": {"kind": "paged-kv-cache", "block_size": 16},
                "scheduler_spec": {
                    "max_running_requests": 1,
                    "batching_policy": {"kind": "chunked-prefill", "token_budget": 64},
                },
                "speculative_spec": {"num_speculative_tokens": 2},
            },
            {},
            "ragged-batch",
        ),
        (
            {
                "engine_mode": "scheduler",
                "batching_method": "continuous-batching",
                "caching_spec": {"kind": "paged-kv-cache", "block_size": 16},
                "scheduler_spec": {
                    "max_running_requests": 1,
                    "batching_policy": {"kind": "ragged-batch", "token_budget": 64},
                },
                "speculative_spec": {"draft_model": "Qwen/Qwen3-0.6B"},
            },
            {},
            "num_speculative_tokens",
        ),
        (
            {
                "engine_mode": "scheduler",
                "batching_method": "continuous-batching",
                "caching_spec": {"kind": "paged-kv-cache", "block_size": 16},
                "scheduler_spec": {
                    "max_running_requests": 1,
                    "batching_policy": {"kind": "ragged-batch", "token_budget": 64},
                },
            },
            {"system": {"speculative_spec": [None, {"draft_model": "Qwen/Qwen3-0.6B"}]}},
            "num_speculative_tokens",
        ),
        (
            {
                "engine_mode": "scheduler",
                "batching_method": "continuous-batching",
                "caching_spec": {"kind": "paged-kv-cache", "block_size": 16},
                "scheduler_spec": {
                    "max_running_requests": 1,
                    "batching_policy": {"kind": "ragged-batch", "token_budget": 64},
                },
            },
            {
                "system": {
                    "speculative_spec": [
                        None,
                        {"num_speculative_tokens": 2, "draft_revision": "rev-only"},
                    ]
                }
            },
            "同时指定 draft_model",
        ),
    ],
)
def test_suite_spec_speculative_cross_field_validation(
    override_system, override_sweep, match
):
    payload = {
        "name": "bad-spec",
        "system": override_system,
        "sweep": override_sweep,
        "workload": {"id": "w", "count": 1, "prompt_len": 8, "output_len": 4},
    }
    with pytest.raises(ValueError, match=match):
        SuiteSpec.model_validate(payload)


def test_release_spec_speculative_validation():
    from mini_infra.bench.spec.release.schema import ReleaseSpec

    scales = {
        scale: {
            "seed_salt": idx,
            "workload": {"count": 1, "prompt_len": 8, "output_len": 4},
        }
        for idx, scale in enumerate(("small", "medium", "large"))
    }
    valid = ReleaseSpec.model_validate(
        {
            "default_seed": 42,
            "system": {
                "engine_mode": "scheduler",
                "batching_method": "continuous-batching",
                "caching_spec": {"kind": "paged-kv-cache", "block_size": 16},
                "scheduler_spec": {
                    "max_running_requests": 4,
                    "batching_policy": {"kind": "ragged-batch", "token_budget": 64},
                },
                "speculative_spec": {
                    "num_speculative_tokens": 2,
                    "draft_model": "Qwen/Qwen3-0.6B",
                },
            },
            "scales": scales,
        }
    )
    assert valid.default_engine_config.speculative_config == SpeculativeConfig(
        2, model="Qwen/Qwen3-0.6B"
    )

    with pytest.raises(ValueError, match="lockstep release 不支持 speculative_spec"):
        ReleaseSpec.model_validate(
            {
                "default_seed": 42,
                "system": {
                    "engine_mode": "lockstep",
                    "batching_method": "fixed-batching",
                    "caching_spec": "dense-kv-cache",
                    "speculative_spec": {
                        "num_speculative_tokens": 2,
                        "draft_model": "Qwen/Qwen3-0.6B",
                    },
                },
                "scales": scales,
            }
        )

    with pytest.raises(ValueError, match="ragged-batch"):
        ReleaseSpec.model_validate(
            {
                "default_seed": 42,
                "system": {
                    "engine_mode": "scheduler",
                    "batching_method": "continuous-batching",
                    "caching_spec": {"kind": "paged-kv-cache", "block_size": 16},
                    "scheduler_spec": {"max_running_requests": 4},
                    "speculative_spec": {
                        "num_speculative_tokens": 2,
                        "draft_model": "Qwen/Qwen3-0.6B",
                    },
                },
                "scales": scales,
            }
        )

    for bad_system, match in [
        (
            {
                "engine_mode": "scheduler",
                "batching_method": "continuous-batching",
                "caching_spec": {"kind": "paged-kv-cache", "block_size": 16},
                "scheduler_spec": {
                    "max_running_requests": 4,
                    "batching_policy": {"kind": "ragged-batch", "token_budget": 64},
                },
                "speculative_spec": {"draft_model": "Qwen/Qwen3-0.6B"},
            },
            "必须提供 num_speculative_tokens",
        ),
        (
            {
                "engine_mode": "scheduler",
                "batching_method": "continuous-batching",
                "caching_spec": {"kind": "paged-kv-cache", "block_size": 16},
                "scheduler_spec": {
                    "max_running_requests": 4,
                    "batching_policy": {"kind": "ragged-batch", "token_budget": 64},
                },
                "speculative_spec": {"num_speculative_tokens": 2},
            },
            "必须提供 draft_model",
        ),
        (
            {
                "engine_mode": "scheduler",
                "batching_method": "continuous-batching",
                "caching_spec": {"kind": "paged-kv-cache", "block_size": 16},
                "scheduler_spec": {
                    "max_running_requests": 4,
                    "batching_policy": {"kind": "ragged-batch", "token_budget": 64},
                },
                "speculative_spec": {
                    "num_speculative_tokens": 2,
                    "draft_revision": "rev-only",
                },
            },
            "同时指定 draft_model",
        ),
        (
            {
                "engine_mode": "scheduler",
                "batching_method": "continuous-batching",
                "caching_spec": "dense-kv-cache",
                "scheduler_spec": {
                    "max_running_requests": 4,
                    "batching_policy": {"kind": "ragged-batch", "token_budget": 64},
                },
                "speculative_spec": {
                    "num_speculative_tokens": 2,
                    "draft_model": "Qwen/Qwen3-0.6B",
                },
            },
            "paged-kv-cache",
        ),
        (
            {
                "engine_mode": "scheduler",
                "batching_method": "fixed-batching",
                "caching_spec": {"kind": "paged-kv-cache", "block_size": 16},
                "scheduler_spec": {
                    "max_running_requests": 4,
                    "batching_policy": {"kind": "ragged-batch", "token_budget": 64},
                },
                "speculative_spec": {
                    "num_speculative_tokens": 2,
                    "draft_model": "Qwen/Qwen3-0.6B",
                },
            },
            "continuous-batching",
        ),
    ]:
        with pytest.raises(ValueError, match=match):
            ReleaseSpec.model_validate(
                {"default_seed": 42, "system": bad_system, "scales": scales}
            )


def test_release_cli_speculative_dry_run_and_validation(
    capsys: pytest.CaptureFixture[str],
):
    assert (
        main(
            [
                "bench",
                "release",
                "--engine",
                "scheduler",
                "--tag",
                "v0.15.0",
                "--release-feature",
                "speculative decoding",
                "--scales",
                "small",
                "--model",
                "Qwen/Qwen3-4B",
                "--dtype",
                "float16",
                "--caching-method",
                "paged-kv-cache",
                "--batching-policy",
                "ragged-batch",
                "--token-budget",
                "256",
                "--attention-backend",
                "flash",
                "--num-speculative-tokens",
                "4",
                "--draft-model",
                "Qwen/Qwen3-0.6B",
                "--draft-revision",
                "rev-draft",
                "--skip-regression",
                "--dry-run",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "--model Qwen/Qwen3-4B" in out
    assert "--dtype float16" in out
    assert "--num-speculative-tokens 4" in out
    assert "--draft-model Qwen/Qwen3-0.6B" in out
    assert "--draft-revision rev-draft" in out
    assert "--batching-policy ragged-batch --token-budget 256" in out

    for extra_args, engine, match in [
        (
            ["--num-speculative-tokens", "4", "--draft-model", "Qwen/Qwen3-0.6B"],
            "lockstep",
            "lockstep 引擎不支持",
        ),
        (
            ["--draft-revision", "rev-1"],
            "lockstep",
            "lockstep 引擎不支持",
        ),
        (
            [
                "--caching-method",
                "paged-kv-cache",
                "--batching-policy",
                "ragged-batch",
                "--token-budget",
                "256",
                "--num-speculative-tokens",
                "4",
            ],
            "scheduler",
            "必须同时指定 --draft-model",
        ),
        (
            ["--draft-model", "Qwen/Qwen3-0.6B"],
            "scheduler",
            "必须同时指定 --num-speculative-tokens",
        ),
        (
            ["--draft-revision", "rev-1"],
            "scheduler",
            "必须同时指定 --num-speculative-tokens",
        ),
        (
            [
                "--caching-method",
                "paged-kv-cache",
                "--batching-policy",
                "chunked-prefill",
                "--token-budget",
                "256",
                "--num-speculative-tokens",
                "4",
                "--draft-model",
                "Qwen/Qwen3-0.6B",
            ],
            "scheduler",
            "ragged-batch",
        ),
    ]:
        with pytest.raises(ValueError, match=match):
            main(
                [
                    "bench",
                    "release",
                    "--engine",
                    engine,
                    "--tag",
                    "dev",
                    "--release-feature",
                    "bad",
                    "--dry-run",
                    *extra_args,
                ]
            )


def test_multi_draft_sweep_expansion_and_default_draft_binding(tmp_path: Path):
    spec_path = tmp_path / "multi-draft.yaml"
    spec_path.write_text(
        """name: multi-draft
execution: {warmup: 0, repeats: 1, interleave: [num_speculative_tokens, draft_model, draft_revision]}
system:
  engine_mode: scheduler
  batching_method: continuous-batching
  caching_spec: {kind: paged-kv-cache, block_size: 4}
  scheduler_spec:
    max_running_requests: 1
    batching_policy: {kind: ragged-batch, token_budget: 64}
sweep:
  system:
    speculative_spec:
      - null
      - {num_speculative_tokens: 2}
      - {num_speculative_tokens: 2, draft_model: "org/draft-explicit", draft_revision: "rev-explicit"}
workload:
  id: w
  prompts: "hello"
  output_len: 4
""",
        encoding="utf-8",
    )
    loaded = load_suite_spec(spec_path)
    assert loaded.has_unbound_draft_model
    assert [cs.speculative_spec for cs in loaded.cases] == [
        None,
        SpeculativeSpec(num_speculative_tokens=2),
        SpeculativeSpec(
            num_speculative_tokens=2,
            draft_model="org/draft-explicit",
            draft_revision="rev-explicit",
        ),
    ]
    with pytest.raises(ValueError, match="必须提供 draft_model"):
        BenchmarkSuite.from_spec(loaded)

    bound_spec = loaded.with_default_draft_model("org/draft-cli", "rev-cli")
    assert not bound_spec.has_unbound_draft_model
    # 再次绑定已无未绑定用例，直接返回原实例
    assert bound_spec.with_default_draft_model("org/other") is bound_spec

    bound = BenchmarkSuite.from_spec(bound_spec)
    assert [c.speculative_config for c in bound.cases] == [
        None,
        SpeculativeConfig(2, model="org/draft-cli", revision="rev-cli"),
        SpeculativeConfig(2, model="org/draft-explicit", revision="rev-explicit"),
    ]
    assert [
        (c.key.num_speculative_tokens, c.key.draft_model, c.key.draft_revision)
        for c in bound.cases
    ] == [
        (None, None, None),
        (2, "org/draft-cli", "rev-cli"),
        (2, "org/draft-explicit", "rev-explicit"),
    ]


def test_comparison_spec_supports_speculative_dims_and_null_baseline():
    spec = ComparisonSpec.model_validate(
        {
            "metrics": [
                {
                    "path": "schedule_metrics.decode_tpot_ms_p50",
                    "kind": "speedup",
                    "name": "decode-TPOT-p50",
                }
            ],
            "group_by": ["workload_id"],
            "baseline": {"num_speculative_tokens": None},
        }
    )
    comp = Comparison.from_spec(spec)
    assert comp.baseline == {CaseDimension.NUM_SPECULATIVE_TOKENS: None}
    assert comp.to_dict()["baseline"] == {"num_speculative_tokens": None}

    spec_draft = ComparisonSpec.model_validate(
        {
            "metrics": [{"path": "schedule_metrics.makespan_ms", "kind": "speedup"}],
            "group_by": ["workload_id"],
            "baseline": {"draft_model": "Qwen/Qwen3-0.6B", "draft_revision": None},
        }
    )
    comp_draft = Comparison.from_spec(spec_draft)
    assert comp_draft.baseline == {
        CaseDimension.DRAFT_MODEL: "Qwen/Qwen3-0.6B",
        CaseDimension.DRAFT_REVISION: None,
    }

    # 非法 baseline 值被拒绝
    for bad_baseline, match in [
        ({"num_speculative_tokens": True}, "正整数或 null"),
        ({"num_speculative_tokens": 0}, "正整数或 null"),
        ({"draft_model": "  "}, "非空字符串或 null"),
        ({"draft_revision": ""}, "非空字符串或 null"),
    ]:
        bad_spec = ComparisonSpec.model_validate(
            {
                "metrics": [{"path": "schedule_metrics.makespan_ms", "kind": "speedup"}],
                "group_by": ["workload_id"],
                "baseline": bad_baseline,
            }
        )
        with pytest.raises(ValueError, match=match):
            Comparison.from_spec(bad_spec)

    # format_summary 呈现 draft 与 spec_k
    base_key = CaseKey(
        workload_id="explain_speculative",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=1,
        block_size=16,
        batching_policy="ragged-batch",
        token_budget=256,
        attention_backend="flash",
    )
    cand_key = CaseKey(
        workload_id="explain_speculative",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=1,
        block_size=16,
        batching_policy="ragged-batch",
        token_budget=256,
        attention_backend="flash",
        num_speculative_tokens=4,
        draft_model="Qwen/Qwen3-0.6B",
    )
    summary = ComparisonResult(
        baseline_key=base_key,
        candidate_key=cand_key,
        metric_path="schedule_metrics.decode_tpot_ms_p50",
        metric_name="decode-TPOT-p50",
        kind=MetricKind.SPEEDUP,
        baseline_value=10.0,
        candidate_value=5.0,
        ratio=0.5,
        relative_delta=-0.5,
    ).format_summary()
    assert "(draft=Qwen3-0.6B)" in summary
    assert "(spec_k=4)" in summary
    assert "speedup 2.00x" in summary


def test_builtin_speculative_draft_lengths_suite_and_interleave_groups():
    loaded = get_suite_spec("scheduler", "target-only-vs-speculative-draft-lengths")
    assert loaded.has_unbound_draft_model
    with pytest.raises(ValueError, match="必须提供 draft_model"):
        BenchmarkSuite.from_spec(loaded)

    bound = get_benchmark_suite(
        "scheduler",
        "target-only-vs-speculative-draft-lengths",
        default_draft_model="Qwen/Qwen3-0.6B",
        default_draft_revision="rev-test",
    )
    assert (bound.warmup, bound.repeats) == (1, 3)
    assert bound.interleave == (
        CaseDimension.NUM_SPECULATIVE_TOKENS,
        CaseDimension.DRAFT_MODEL,
        CaseDimension.DRAFT_REVISION,
    )
    assert len(bound.cases) == 15
    assert [(c.workload_id, c.key.num_speculative_tokens) for c in bound.cases] == [
        (wid, k)
        for wid in ("explain_speculative", "code_is_prime", "repetitive_pattern")
        for k in (None, 1, 2, 4, 8)
    ]

    prompts_by_wid = {
        c.workload_id: c.workload_profile.prompt_source for c in bound.cases
    }
    assert prompts_by_wid == {
        "explain_speculative": TextPrompts(
            prompts=("请解释推测解码为什么需要验证候选 token，并给出一个简短例子。",)
        ),
        "code_is_prime": TextPrompts(
            prompts=("请继续下面的代码，只输出函数体：\ndef is_prime(number):\n",)
        ),
        "repetitive_pattern": TextPrompts(
            prompts=(
                "下面是一段重复格式的数据：项目1=完成，项目2=完成，项目3=完成。请继续写到项目10。",
            )
        ),
    }
    assert all(c.workload_profile.output_budgets == (64,) for c in bound.cases)

    assert bound.comparison is not None
    assert bound.comparison.group_by == (CaseDimension.WORKLOAD_ID,)
    assert bound.comparison.baseline == {CaseDimension.NUM_SPECULATIVE_TOKENS: None}
    assert [m.name for m in bound.comparison.metrics] == [
        "decode-TPOT-p50",
        "TTFT-p50",
        "makespan",
        "throughput",
        "peak-mem",
    ]

    # 绑定默认 Draft 后，同 workload 的 target-only 与 k=1/2/4/8 仍落在同一交替分组内
    plan = build_scheduler_run_plan(
        bound.cases,
        warmup=bound.warmup,
        repeats=bound.repeats,
        interleave=bound.interleave,
    )
    assert len(plan) == 3 * (5 * 1 + 5 * 3)
    assert {p.interleave_group_idx for p in plan} == {0, 1, 2}
    for group_idx, expected_wid in enumerate(
        ("explain_speculative", "code_is_prime", "repetitive_pattern")
    ):
        group_steps = [p for p in plan if p.interleave_group_idx == group_idx]
        assert len(group_steps) == 20
        assert {p.case.workload_id for p in group_steps} == {expected_wid}
        assert {p.case.key.num_speculative_tokens for p in group_steps} == {
            None,
            1,
            2,
            4,
            8,
        }


def test_sweep_cli_speculative_validation_and_dry_run(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    # 1. lockstep 拒绝 --draft-model / --draft-revision
    with pytest.raises(SystemExit, match="lockstep 引擎不支持"):
        main(
            [
                "bench",
                "sweep",
                "--engine",
                "lockstep",
                "--tag",
                "t",
                "--all",
                "--dry-run",
                "--draft-model",
                "Qwen/Qwen3-0.6B",
            ]
        )

    # 2. 单独传 --draft-revision 被拒绝
    with pytest.raises(SystemExit, match="必须同时指定 --draft-model"):
        main(
            [
                "bench",
                "sweep",
                "--engine",
                "scheduler",
                "--tag",
                "t",
                "--suite",
                "target-only-vs-speculative-draft-lengths",
                "--dry-run",
                "--draft-revision",
                "rev-1",
            ]
        )

    # 3. --all --dry-run 不要求强制传 --draft-model，保证全量 dry-run 可用
    assert (
        main(
            [
                "bench",
                "sweep",
                "--engine",
                "scheduler",
                "--tag",
                "t",
                "--all",
                "--dry-run",
            ]
        )
        == 0
    )
    all_out = capsys.readouterr().out
    assert "Suite: target-only-vs-speculative-draft-lengths" in all_out

    # 4. --dry-run 带 --draft-model 展示绑定后的真实 CaseKey
    assert (
        main(
            [
                "bench",
                "sweep",
                "--engine",
                "scheduler",
                "--tag",
                "t",
                "--suite",
                "target-only-vs-speculative-draft-lengths",
                "--draft-model",
                "Qwen/Qwen3-0.6B",
                "--dry-run",
            ]
        )
        == 0
    )
    bound_out = capsys.readouterr().out
    assert "model=Qwen/Qwen3-0.6B" in bound_out
    assert "共 60 步" in bound_out

    # 5. 非 dry-run 缺失 --draft-model 时在打开 BenchmarkExecutionContext 前立即 fail fast
    def _must_not_load(_args):
        raise AssertionError("未绑定 draft_model 时不应进入 BenchmarkExecutionContext")

    monkeypatch.setattr(sweep_cmd.BenchmarkExecutionContext, "from_args", _must_not_load)
    with pytest.raises(SystemExit, match="未指定 draft_model"):
        main(
            [
                "bench",
                "sweep",
                "--engine",
                "scheduler",
                "--tag",
                "t",
                "--suite",
                "target-only-vs-speculative-draft-lengths",
            ]
        )


def test_speculative_suite_cpu_e2e_single_and_multi_draft(
    tmp_path: Path,
    diverse_model_config,
    small_draft_model_config,
):
    # 1. 单 Draft 套件（with_default_draft_model）端到端：parity + comparison + 落盘
    single_yaml = tmp_path / "mini-spec-single.yaml"
    single_yaml.write_text(
        """name: mini-spec-single
execution:
  warmup: 0
  repeats: 1
  interleave: [num_speculative_tokens, draft_model, draft_revision]
system:
  engine_mode: scheduler
  batching_method: continuous-batching
  caching_spec: {kind: paged-kv-cache, block_size: 4}
  scheduler_spec:
    max_running_requests: 1
    batching_policy: {kind: ragged-batch, token_budget: 64}
sweep:
  system:
    speculative_spec:
      - null
      - {num_speculative_tokens: 1}
      - {num_speculative_tokens: 2}
workload:
  id: nl_one
  prompts: "explain speculative decoding"
  output_len: 5
comparison:
  group_by: [workload_id]
  baseline: {num_speculative_tokens: null}
  metrics:
    - {path: schedule_metrics.decode_tpot_ms_p50, kind: speedup, name: decode-TPOT-p50}
    - {path: schedule_metrics.makespan_ms, kind: speedup, name: makespan}
""",
        encoding="utf-8",
    )
    raw_spec = load_suite_spec(single_yaml)
    suite = BenchmarkSuite.from_spec(
        raw_spec, default_draft_model=small_draft_model_config.model
    )

    parser = build_parser()
    out_path = tmp_path / "single_draft_out.json"
    exec_args = parser.parse_args(
        [
            "bench",
            "sweep",
            "--engine",
            "scheduler",
            "--tag",
            "spec-s5",
            "--model",
            diverse_model_config.model,
            "--spec",
            str(single_yaml),
            "--draft-model",
            small_draft_model_config.model,
            "--output",
            str(out_path),
        ]
    )

    tok = _FakeTokenizer(vocab_size=diverse_model_config.vocab_size)
    with open_resource_pool() as pool:
        target_model = pool.acquire_model(diverse_model_config, torch.device("cpu"))
        ctx = BenchmarkExecutionContext(
            model_config=diverse_model_config,
            tokenizer=tok,
            device=torch.device("cpu"),
            env={"gpu": "CPU", "torch": torch.__version__},
            peaks=HardwarePeakSpecs(bandwidth_gbs=None, tflops=None),
            cost=ModelCostProfile.from_model(target_model),
            git={"commit": "abc1234", "branch": "main", "dirty": False, "message": ""},
            correctness_cache={
                cfg: CorrectnessReport(checked=True, passed=True, match_ratio=1.0)
                for cfg in suite.engine_configs()
            },
            resource_pool=pool,
        )

        # 词表不匹配的 Draft 在执行前立即报错
        bad_vocab_cfg = Qwen3Config(
            vocab_size=diverse_model_config.vocab_size + 16,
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
        bad_vocab_dir = save_model_dir(
            Qwen3ForCausalLM(bad_vocab_cfg).eval(), tmp_path / "bad_vocab_draft"
        )
        bad_vocab_suite = BenchmarkSuite.from_spec(
            raw_spec, default_draft_model=bad_vocab_dir.model
        )
        with pytest.raises(ValueError, match="vocab_size"):
            execute_scheduler_suite(
                ctx, exec_args, bad_vocab_suite, tmp_path / "bad.json"
            )

        summary = execute_scheduler_suite(ctx, exec_args, suite, out_path)

    assert summary.num_cases == 3
    assert len(summary.comparison_lines) == 4  # 2 candidates * 2 metrics
    rec = load_benchmark_record(out_path)
    assert "draft_model" not in rec.config
    assert "draft_parameter_bytes" not in rec.config
    assert "target_parameter_bytes" not in rec.config
    assert rec.model_cost is not None and rec.model_cost["weight_bytes"] > 0
    assert len(rec.cases) == 3
    assert rec.cases[0].speculative_config is None
    assert rec.cases[0].speculative_metrics is None
    assert rec.cases[1].speculative_config is not None
    assert rec.cases[1].speculative_config.num_speculative_tokens == 1
    assert rec.cases[1].speculative_config.draft_model == small_draft_model_config.model
    assert rec.cases[1].speculative_metrics is not None
    assert rec.cases[1].speculative_metrics.num_speculative_tokens == 1
    assert rec.cases[2].speculative_config is not None
    assert rec.cases[2].speculative_config.num_speculative_tokens == 2
    assert rec.cases[2].speculative_config.draft_model == small_draft_model_config.model
    assert rec.cases[2].speculative_metrics is not None
    assert rec.cases[2].speculative_metrics.num_speculative_tokens == 2
    assert all(c.prompts == ["explain speculative decoding"] for c in rec.cases)
    assert len(rec.comparisons) == 4

    # 2. 多 Draft 扫描套件（YAML 声明两个不同 Draft 模型）：每个 Case 独立保留自身
    # speculative_config，顶层不重复存储 draft 字段
    multi_yaml = tmp_path / "mini-spec-multi.yaml"
    multi_yaml.write_text(
        f"""name: mini-spec-multi
execution:
  warmup: 0
  repeats: 1
  interleave: [num_speculative_tokens, draft_model, draft_revision]
system:
  engine_mode: scheduler
  batching_method: continuous-batching
  caching_spec: {{kind: paged-kv-cache, block_size: 4}}
  scheduler_spec:
    max_running_requests: 1
    batching_policy: {{kind: ragged-batch, token_budget: 64}}
sweep:
  system:
    speculative_spec:
      - null
      - {{num_speculative_tokens: 2, draft_model: "{small_draft_model_config.model}"}}
      - {{num_speculative_tokens: 2, draft_model: "{diverse_model_config.model}"}}
workload:
  id: nl_multi
  prompts: "hello world"
  output_len: 4
comparison:
  group_by: [workload_id]
  baseline: {{num_speculative_tokens: null}}
  metrics:
    - {{path: schedule_metrics.makespan_ms, kind: speedup, name: makespan}}
""",
        encoding="utf-8",
    )
    multi_suite = load_benchmark_suite(multi_yaml, expected_engine="scheduler")
    multi_out = tmp_path / "multi_draft_out.json"
    multi_args = parser.parse_args(
        [
            "bench",
            "sweep",
            "--engine",
            "scheduler",
            "--tag",
            "spec-multi",
            "--model",
            diverse_model_config.model,
            "--spec",
            str(multi_yaml),
            "--output",
            str(multi_out),
        ]
    )
    with open_resource_pool() as pool:
        target_model = pool.acquire_model(diverse_model_config, torch.device("cpu"))
        ctx_multi = BenchmarkExecutionContext(
            model_config=diverse_model_config,
            tokenizer=tok,
            device=torch.device("cpu"),
            env={"gpu": "CPU", "torch": torch.__version__},
            peaks=HardwarePeakSpecs(bandwidth_gbs=None, tflops=None),
            cost=ModelCostProfile.from_model(target_model),
            git={"commit": "abc1234", "branch": "main", "dirty": False, "message": ""},
            correctness_cache={
                cfg: CorrectnessReport(checked=True, passed=True, match_ratio=1.0)
                for cfg in multi_suite.engine_configs()
            },
            resource_pool=pool,
        )
        execute_scheduler_suite(ctx_multi, multi_args, multi_suite, multi_out)

    multi_rec = load_benchmark_record(multi_out)
    assert "draft_model" not in multi_rec.config
    assert "draft_parameter_bytes" not in multi_rec.config
    assert multi_rec.cases[0].speculative_config is None
    assert multi_rec.cases[1].speculative_config is not None
    assert multi_rec.cases[1].speculative_config.num_speculative_tokens == 2
    assert (
        multi_rec.cases[1].speculative_config.draft_model
        == small_draft_model_config.model
    )
    assert multi_rec.cases[2].speculative_config is not None
    assert multi_rec.cases[2].speculative_config.num_speculative_tokens == 2
    assert multi_rec.cases[2].speculative_config.draft_model == diverse_model_config.model
    assert len(multi_rec.comparisons) == 2
    assert {c.candidate_key.draft_model for c in multi_rec.comparisons} == {
        small_draft_model_config.model,
        diverse_model_config.model,
    }


def test_run_suite_speculative_end_to_end_and_comparisons(
    tmp_path: Path, diverse_model_config, small_draft_model_config
):
    spec_path = tmp_path / "mini-spec-run.yaml"
    spec_path.write_text(
        f"""name: mini-spec-run
execution: {{warmup: 0, repeats: 1}}
system:
  engine_mode: scheduler
  batching_method: continuous-batching
  caching_spec: {{kind: paged-kv-cache, block_size: 4}}
  scheduler_spec:
    max_running_requests: 1
    batching_policy: {{kind: ragged-batch, token_budget: 64}}
sweep:
  system:
    speculative_spec:
      - null
      - {{num_speculative_tokens: 2, draft_model: "{small_draft_model_config.model}"}}
workload:
  id: w
  count: 1
  prompt_len: 4
  output_len: 4
comparison:
  group_by: [workload_id]
  baseline: {{num_speculative_tokens: null}}
  metrics:
    - {{path: schedule_metrics.decode_tpot_ms_p50, kind: speedup, name: decode-TPOT-p50}}
""",
        encoding="utf-8",
    )
    loaded = load_suite_spec(spec_path)
    suite = load_benchmark_suite(spec_path, expected_engine="scheduler")
    assert len(loaded.cases) == 2
    with open_resource_pool():
        results = run_suite(
            model_config=diverse_model_config,
            device=torch.device("cpu"),
            suite=suite,
        )
    assert len(results) == 2
    assert suite.comparison is not None
    comps = compute_comparisons(results, suite.comparison)
    assert len(comps) == 1
    assert comps[0].metric_name == "decode-TPOT-p50"
    json.dumps(comps[0].to_dict())
