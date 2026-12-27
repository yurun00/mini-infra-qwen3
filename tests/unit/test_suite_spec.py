"""bench.spec：YAML suite 声明的加载、校验、展开，以及与旧手写 suite 的 parity 快照对照
（纯 CPU）。"""

import hashlib
import json
from pathlib import Path
from typing import Any

import pydantic
import pytest

from mini_infra.bench.cases import SyntheticPrompts, TextPrompts
from mini_infra.bench.paths import SPECS_DIR
from mini_infra.bench.spec import (
    deep_merge,
    discover_suite_specs,
    expand_suite_spec,
    expand_workload,
    get_suite_spec,
    load_raw_spec,
    load_suite_spec,
)
from mini_infra.bench.suite import BenchmarkSuite, get_benchmark_suite
from mini_infra.config import (
    BatchingMethod,
    PagedCacheConfig,
)
from mini_infra.core import collapse_uniform

GOLDEN = json.loads(
    (Path(__file__).parent / "data" / "suite_cases_golden.json").read_text(
        encoding="utf-8"
    )
)
VOCAB = GOLDEN["vocab_size"]


def _digest(token_ids: tuple[int, ...]) -> str:
    return hashlib.sha256(",".join(map(str, token_ids)).encode()).hexdigest()[:16]


def _scheduler_entry(name: str) -> dict[str, Any]:
    loaded = get_suite_spec("scheduler", name)
    suite = BenchmarkSuite.from_spec(loaded)
    cases = []
    for c in suite.cases:
        prof = c.workload_profile
        match prof.prompt_source:
            case SyntheticPrompts():
                specs = [
                    [
                        s.request_idx,
                        _digest(s.token_ids),
                        len(s.token_ids),
                        s.max_new_tokens,
                        s.arrival_ms,
                    ]
                    for s in prof.to_payload(VOCAB)
                ]
            case TextPrompts(prompts=prompts):
                specs = [
                    [request_idx, prompt, max_new_tokens, arrival_ms]
                    for request_idx, (prompt, max_new_tokens, arrival_ms) in enumerate(
                        zip(prompts, prof.output_budgets, prof.arrival_ms)
                    )
                ]
        cases.append(
            {
                "workload_id": c.workload_id,
                "engine_config": str(c.engine_config),
                "max_running_requests": c.scheduler_config.max_running_requests,
                "paged_cache_config": (
                    {
                        "block_size": c.kv_cache_config.block_size,
                        "num_blocks": c.kv_cache_config.num_blocks,
                    }
                    if isinstance(c.kv_cache_config, PagedCacheConfig)
                    else None
                ),
                "specs": specs,
            }
        )
    assert suite.comparison is not None
    return {
        "warmup": suite.warmup,
        "repeats": suite.repeats,
        "max_running_requests": loaded.spec.system.scheduler_spec.max_running_requests,
        "interleave": [d.value for d in suite.interleave],
        "engine_configs": [str(m) for m in suite.engine_configs()],
        "comparison": suite.comparison.to_dict(),
        "cases": cases,
    }


def _lockstep_entry(name: str) -> dict[str, Any]:
    suite = get_benchmark_suite("lockstep", name)
    cases = []
    for c in suite.cases:
        prof = c.workload_profile
        pl = collapse_uniform(prof.prompt_source.prompt_lens)
        mn = collapse_uniform(prof.output_budgets)
        cases.append(
            {
                "engine_config": str(c.engine_config),
                "num_total_requests": prof.num_total_requests,
                "prompt_len": list(pl) if isinstance(pl, tuple) else pl,
                "max_new_tokens": list(mn) if isinstance(mn, tuple) else mn,
            }
        )
    return {
        "warmup": suite.warmup,
        "repeats": suite.repeats,
        "engine_configs": [str(m) for m in suite.engine_configs()],
        "cases": cases,
    }


def test_builtin_specs_cover_golden_suites():
    assert set(discover_suite_specs("scheduler")) == set(GOLDEN["scheduler"])
    assert set(discover_suite_specs("lockstep")) == set(GOLDEN["lockstep"])


@pytest.mark.parametrize("name", sorted(GOLDEN["scheduler"]))
def test_scheduler_yaml_matches_legacy_golden(name):
    expected = GOLDEN["scheduler"][name]
    actual = _scheduler_entry(name)
    expected_cmp = expected.pop("comparison")
    actual_cmp = actual.pop("comparison")
    assert actual == expected
    assert actual_cmp == expected_cmp


@pytest.mark.parametrize("name", sorted(GOLDEN["lockstep"]))
def test_lockstep_yaml_matches_legacy_golden(name):
    assert _lockstep_entry(name) == GOLDEN["lockstep"][name]


def test_bases_are_not_discoverable_or_loadable_as_suites():
    assert "fixed_vs_continuous" not in discover_suite_specs("scheduler")
    with pytest.raises(ValueError, match="Field required"):
        load_suite_spec(
            SPECS_DIR / "ablation" / "scheduler" / "_bases" / "fixed_vs_continuous.yaml"
        )


def test_get_suite_spec_unknown_name():
    with pytest.raises(ValueError, match="未知 scheduler suite"):
        get_suite_spec("scheduler", "non-existent")


def test_suite_info_is_json_serializable_and_hash_is_stable():
    loaded = get_suite_spec("scheduler", "dense-vs-paged-block-size")
    info = loaded.info()
    json.dumps(info)
    assert info["name"] == "dense-vs-paged-block-size"
    assert (
        info["spec_sha256"]
        == get_suite_spec("scheduler", "dense-vs-paged-block-size").sha256
    )
    assert info["spec"]["sweep"] == {
        "system": {
            "caching_spec": [
                "dense-kv-cache",
                {"kind": "paged-kv-cache", "block_size": 8},
                {"kind": "paged-kv-cache", "block_size": 16},
                {"kind": "paged-kv-cache", "block_size": 32},
                {"kind": "paged-kv-cache", "block_size": 64},
            ],
        }
    }


# --------------------------------------------------------------------------- 合成 YAML 的
# 行为测试

_SCHEDULER_BASE = """
name: demo
system:
  engine_mode: scheduler
  batching_method: continuous-batching
  caching_spec: dense-kv-cache
  scheduler_spec:
    max_running_requests: 4
workload:
  id: w
  count: 2
  prompt_len: 8
  output_len: 4
"""


def _write(tmp_path: Path, text: str, name: str = "demo") -> Path:
    path = tmp_path / f"{name}.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_caching_spec_variants_in_sweep_expand_in_order(tmp_path):
    text = (
        _SCHEDULER_BASE
        + "sweep:\n  system:\n    caching_spec:\n"
        + "      - dense-kv-cache\n"
        + "      - {kind: paged-kv-cache, block_size: 4}\n"
        + "      - {kind: paged-kv-cache, block_size: 8}\n"
    )
    cases = load_suite_spec(_write(tmp_path, text)).cases
    assert [
        (
            cs.caching_spec.kv_cache_config.kind,
            (
                cs.caching_spec.kv_cache_config.block_size
                if isinstance(cs.caching_spec.kv_cache_config, PagedCacheConfig)
                else None
            ),
        )
        for cs in cases
    ] == [
        ("dense-kv-cache", None),
        ("paged-kv-cache", 4),
        ("paged-kv-cache", 8),
    ]


def test_workload_cartesian_sweep_and_type_preserving_interpolation(tmp_path):
    text = """
name: demo
system:
  engine_mode: scheduler
  batching_method: fixed-batching
  caching_spec: dense-kv-cache
  scheduler_spec:
    max_running_requests: 4
workload:
  vars: {n: 1, plen: 8}
  id: "w_${n}_${plen}"
  count: "${n}"
  prompt_len: "${plen}"
  output_len: 4
sweep:
  workload:
    n: [1, 2]
    plen: [8, 16]
"""
    spec = load_suite_spec(_write(tmp_path, text)).spec
    workloads = expand_workload(spec)
    assert [
        (w.workload_id, w.num_total_requests, w.prompt_source.prompt_lens[0])
        for w in workloads
    ] == [
        ("w_1_8", 1, 8),
        ("w_1_16", 1, 16),
        ("w_2_8", 2, 8),
        ("w_2_16", 2, 16),
    ]
    case_specs = expand_suite_spec(spec)
    assert [
        (
            cs.workload.workload_id,
            cs.workload.num_total_requests,
            cs.workload.prompt_source.prompt_lens[0],
        )
        for cs in case_specs
    ] == [
        ("w_1_8", 1, 8),
        ("w_1_16", 1, 16),
        ("w_2_8", 2, 8),
        ("w_2_16", 2, 16),
    ]


def test_scalar_length_is_broadcast_and_list_is_per_request(tmp_path):
    text = """
name: demo
system:
  engine_mode: lockstep
  batching_method: fixed-batching
  caching_spec: dense-kv-cache
workload:
  id: w
  count: 2
  prompt_len: [8, 8]
  output_len: 4
"""
    (cs,) = load_suite_spec(_write(tmp_path, text)).cases
    assert cs.workload.prompt_source.prompt_lens == (8, 8)
    assert cs.workload.output_budgets == (4, 4)


def test_extends_deep_merges_mappings_and_replaces_lists(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "system:\n"
        "  engine_mode: scheduler\n"
        "  batching_method: fixed-batching\n"
        "  caching_spec: dense-kv-cache\n"
        "  scheduler_spec:\n"
        "    max_running_requests: 4\n"
        "sweep:\n"
        "  system:\n"
        "    batching_method: [fixed-batching, continuous-batching]\n",
        encoding="utf-8",
    )
    child = _write(
        tmp_path,
        "name: demo\nextends: base.yaml\nsystem:\n  batching_method: continuous-batching\n"
        "workload: {id: w, count: 1, prompt_len: 8, output_len: 4}\n",
    )
    raw = load_raw_spec(child)
    assert raw["system"] == {
        "engine_mode": "scheduler",
        "batching_method": "continuous-batching",
        "caching_spec": "dense-kv-cache",
        "scheduler_spec": {
            "max_running_requests": 4,
        },
    }
    assert "extends" not in raw
    assert load_suite_spec(child).spec.system.batching_method == BatchingMethod.CONTINUOUS


def test_extends_cycle_is_rejected(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="循环"):
        load_raw_spec(tmp_path / "a.yaml")


def test_deep_merge_does_not_mutate_inputs():
    base = {"a": {"b": 1}, "c": [1]}
    override = {"a": {"d": 2}, "c": [2]}
    assert deep_merge(base, override) == {"a": {"b": 1, "d": 2}, "c": [2]}
    assert base == {"a": {"b": 1}, "c": [1]}


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda t: t.replace("count: 2", "count: 2\n  count: 3"), "重复 key"),
        (lambda t: t.replace("name: demo", "name: Demo_X"), "只能包含"),
        (lambda t: t + "unknown_field: 1\n", "Extra inputs"),
        (
            lambda t: t.replace("prompt_len: 8", "prompt_len: 0"),
            "greater than 0",
        ),
        (lambda t: t.replace("prompt_len: 8", "prompt_len: true"), "布尔"),
        (
            lambda t: t.replace("prompt_len: 8", "prompt_len: [8]"),
            "必须等于 count",
        ),
        (
            lambda t: t.replace("prompt_len: 8", "prompt_len: {ladder: {max: 8}}"),
            "count == 4",
        ),
        (
            lambda t: t.replace("  scheduler_spec:\n    max_running_requests: 4\n", ""),
            "max_running_requests",
        ),
        (
            lambda t: t + "sweep:\n  workload:\n    nope: [1]\n",
            "未在 workload.vars 中声明",
        ),
        (
            lambda t: t + "sweep:\n  system:\n    caching_spec: []\n",
            "at least 1",
        ),
        (
            lambda t: t + "sweep:\n  system:\n    block_size: [8]\n",
            "Extra inputs",
        ),
        (
            lambda t: t.replace("output_len: 4", "output_len: ${missing}"),
            "未定义的变量",
        ),
        (
            lambda t: t + "checks:\n  - min_max_running_requests: 8\n",
            "要求 max_running_requests >= 8",
        ),
    ],
)
def test_invalid_scheduler_specs_are_rejected_at_load(tmp_path, mutation, message):
    with pytest.raises(Exception, match=message):
        load_suite_spec(_write(tmp_path, mutation(_SCHEDULER_BASE)))


def test_scheduler_spec_sweep_expands_as_innermost_axis(tmp_path):
    from mini_infra.config import (
        DenseCacheConfig,
        PagedCacheConfig,
        PrefillFirstConfig,
        SchedulerConfig,
        TokenBudgetConfig,
    )

    text = (
        _SCHEDULER_BASE
        + "sweep:\n  system:\n"
        + "    caching_spec: [dense-kv-cache, paged-kv-cache]\n"
        + "    scheduler_spec:\n"
        + "      - {batching_policy: prefill-first}\n"
        + "      - {batching_policy: {kind: token-budget, token_budget: 64}}\n"
    )
    loaded = load_suite_spec(_write(tmp_path, text))
    assert [
        (cs.caching_spec.kind, cs.scheduler_spec.scheduler_config) for cs in loaded.cases
    ] == [
        (
            "dense-kv-cache",
            SchedulerConfig(max_running_requests=4, batching_policy=PrefillFirstConfig()),
        ),
        (
            "dense-kv-cache",
            SchedulerConfig(
                max_running_requests=4, batching_policy=TokenBudgetConfig(64)
            ),
        ),
        (
            "paged-kv-cache",
            SchedulerConfig(max_running_requests=4, batching_policy=PrefillFirstConfig()),
        ),
        (
            "paged-kv-cache",
            SchedulerConfig(
                max_running_requests=4, batching_policy=TokenBudgetConfig(64)
            ),
        ),
    ]
    suite = BenchmarkSuite.from_spec(loaded)
    assert [c.key.token_budget for c in suite.cases] == [None, 64, None, 64]
    # 基线 system 未声明 batching_policy 时默认 prefill-first，既有 suite 的 engine_config
    # 字符串不变
    default_suite = BenchmarkSuite.from_spec(
        load_suite_spec(_write(tmp_path, _SCHEDULER_BASE))
    )
    assert [str(m) for m in default_suite.engine_configs()] == [
        "dense-kv-cache+continuous-batching+mrr=4"
    ]

    # 基线 system.scheduler_spec 声明了 batching_policy 时，仅扫描 max_running_requests 的
    # sweep 项也会继承该策略
    inherit_policy_text = (
        _SCHEDULER_BASE.replace(
            "  scheduler_spec:\n    max_running_requests: 4\n",
            "  scheduler_spec: {max_running_requests: 4, batching_policy: {kind: token-budget, token_budget: 64}}\n",
        )
        + "sweep:\n  system:\n    scheduler_spec:\n"
        + "      - {max_running_requests: 2}\n"
        + "      - {max_running_requests: 8}\n"
    )
    inherited = load_suite_spec(_write(tmp_path, inherit_policy_text))
    assert [cs.scheduler_spec.scheduler_config for cs in inherited.cases] == [
        SchedulerConfig(max_running_requests=2, batching_policy=TokenBudgetConfig(64)),
        SchedulerConfig(max_running_requests=8, batching_policy=TokenBudgetConfig(64)),
    ]

    # 基线 system.caching_spec 为 paged-kv-cache(block_size=32) 时，sweep 中同类变体自动继
    # 承未指定的 block_size
    inherit_cache_text = (
        _SCHEDULER_BASE.replace(
            "  caching_spec: dense-kv-cache\n",
            "  caching_spec: {kind: paged-kv-cache, block_size: 32}\n",
        )
        + "sweep:\n  system:\n    caching_spec:\n"
        + "      - dense-kv-cache\n"
        + "      - paged-kv-cache\n"
        + "      - {kind: paged-kv-cache, num_blocks: 64}\n"
    )
    inherited_cache = load_suite_spec(_write(tmp_path, inherit_cache_text))

    assert [cs.caching_spec.kv_cache_config for cs in inherited_cache.cases] == [
        DenseCacheConfig(),
        PagedCacheConfig(block_size=32, num_blocks=None),
        PagedCacheConfig(block_size=32, num_blocks=64),
    ]


@pytest.mark.parametrize(
    ("tail", "message"),
    [
        # token-budget 仅支持 continuous-batching（含 sweep 中任一生效的 batching_method）
        (
            "sweep:\n  system:\n    batching_method: [fixed-batching, continuous-batching]\n"
            "    scheduler_spec:\n"
            "      - {batching_policy: {kind: token-budget, token_budget: 64}}\n",
            "continuous-batching",
        ),
        # token_budget 不得小于任一生效的 max_running_requests（含继承自
        # system.scheduler_spec 的 4）
        (
            "sweep:\n  system:\n"
            "    scheduler_spec:\n"
            "      - {batching_policy: {kind: token-budget, token_budget: 2}}\n",
            "不能小于",
        ),
        # token_budget 不得小于 sweep.system.scheduler_spec 显式覆盖的
        # max_running_requests
        (
            "sweep:\n  system:\n"
            "    scheduler_spec:\n"
            "      - {max_running_requests: 2, batching_policy: {kind: token-budget, token_budget: 4}}\n"
            "      - {max_running_requests: 8, batching_policy: {kind: token-budget, token_budget: 4}}\n",
            "不能小于",
        ),
        (
            "sweep:\n  system:\n    scheduler_spec: [{batching_policy: token-budget}]\n",
            "token_budget",
        ),
        (
            "sweep:\n  system:\n    scheduler_spec: [{batching_policy: {kind: token-budget, token_budget: 0}}]\n",
            "greater than 0",
        ),
        (
            "sweep:\n  system:\n    scheduler_spec: [{batching_policy: budgeted}]\n",
            "does not match any of the expected tags",
        ),
        # chunked-prefill 除要求 continuous-batching 外，还要求生效的 caching_spec 全部为
        # paged-kv-cache
        (
            "sweep:\n  system:\n    scheduler_spec:\n"
            "      - {batching_policy: {kind: chunked-prefill, token_budget: 64}}\n",
            "paged-kv-cache",
        ),
        (
            "sweep:\n  system:\n    caching_spec: [dense-kv-cache, paged-kv-cache]\n"
            "    scheduler_spec:\n"
            "      - {batching_policy: {kind: chunked-prefill, token_budget: 64}}\n",
            "paged-kv-cache",
        ),
        (
            "sweep:\n  system:\n    batching_method: [fixed-batching, continuous-batching]\n"
            "    caching_spec: [paged-kv-cache]\n"
            "    scheduler_spec:\n"
            "      - {batching_policy: {kind: chunked-prefill, token_budget: 64}}\n",
            "continuous-batching",
        ),
        (
            "sweep:\n  system:\n    caching_spec: [paged-kv-cache]\n"
            "    scheduler_spec:\n"
            "      - {batching_policy: {kind: chunked-prefill, token_budget: 2}}\n",
            "不能小于",
        ),
        (
            "sweep:\n  system:\n    scheduler_spec: [prefill-first]\n",
            "Input should be a valid dictionary",
        ),
    ],
)
def test_invalid_scheduler_spec_combinations_are_rejected(tmp_path, tail, message):
    with pytest.raises(Exception, match=message):
        load_suite_spec(_write(tmp_path, _SCHEDULER_BASE + tail))


def test_baseline_scheduler_spec_and_lockstep_rejection(tmp_path):
    from mini_infra.config import (
        SchedulerConfig,
        TokenBudgetConfig,
    )

    text = _SCHEDULER_BASE.replace(
        "  scheduler_spec:\n    max_running_requests: 4\n",
        "  scheduler_spec: {max_running_requests: 4, batching_policy: {kind: token-budget, token_budget: 4}}\n",
    )
    (case,) = load_suite_spec(_write(tmp_path, text)).cases
    assert case.scheduler_spec.scheduler_config == SchedulerConfig(
        max_running_requests=4,
        batching_policy=TokenBudgetConfig(4),
    )

    lockstep = """
name: demo
system:
  engine_mode: lockstep
  batching_method: fixed-batching
  scheduler_spec: {batching_policy: {kind: token-budget, token_budget: 4}}
workload: {id: w, count: 1, prompt_len: 8, output_len: 4}
"""
    with pytest.raises(ValueError, match="lockstep suite 不支持 token-budget"):
        load_suite_spec(_write(tmp_path, lockstep))

    lockstep_cp = lockstep.replace("token-budget", "chunked-prefill")
    with pytest.raises(ValueError, match="lockstep suite 不支持 chunked-prefill"):
        load_suite_spec(_write(tmp_path, lockstep_cp))


def test_system_spec_scheduler_spec_default_engine_config():
    """验证 SystemSpec.scheduler_spec 解析与 default_engine_config 透传。"""
    from mini_infra.bench.spec.common import SystemSpec
    from mini_infra.config import (
        ChunkedPrefillConfig,
        PrefillFirstConfig,
        RaggedBatchConfig,
        SchedulerConfig,
        TokenBudgetConfig,
    )

    default_sys = SystemSpec.model_validate(
        {"engine_mode": "scheduler", "batching_method": "continuous-batching"}
    )
    assert default_sys.default_engine_config.scheduler_config == SchedulerConfig(
        batching_policy=PrefillFirstConfig()
    )

    budget_sys = SystemSpec.model_validate(
        {
            "engine_mode": "scheduler",
            "batching_method": "continuous-batching",
            "scheduler_spec": {
                "max_running_requests": 4,
                "batching_policy": {
                    "kind": "token-budget",
                    "token_budget": 128,
                },
            },
        }
    )
    assert budget_sys.default_engine_config.scheduler_config == SchedulerConfig(
        max_running_requests=4,
        batching_policy=TokenBudgetConfig(128),
    )

    chunked_sys = SystemSpec.model_validate(
        {
            "engine_mode": "scheduler",
            "batching_method": "continuous-batching",
            "caching_spec": "paged-kv-cache",
            "scheduler_spec": {
                "max_running_requests": 4,
                "batching_policy": {
                    "kind": "chunked-prefill",
                    "token_budget": 256,
                },
            },
        }
    )
    assert chunked_sys.default_engine_config.scheduler_config == SchedulerConfig(
        max_running_requests=4,
        batching_policy=ChunkedPrefillConfig(256),
    )

    ragged_sys = SystemSpec.model_validate(
        {
            "engine_mode": "scheduler",
            "batching_method": "continuous-batching",
            "caching_spec": "paged-kv-cache",
            "scheduler_spec": {
                "max_running_requests": 4,
                "batching_policy": {
                    "kind": "ragged-batch",
                    "token_budget": 256,
                },
            },
        }
    )
    assert ragged_sys.default_engine_config.scheduler_config == SchedulerConfig(
        max_running_requests=4,
        batching_policy=RaggedBatchConfig(256),
    )


def test_filename_must_match_name(tmp_path):
    with pytest.raises(ValueError, match="文件名"):
        load_suite_spec(_write(tmp_path, _SCHEDULER_BASE, name="other"))


def test_free_batch_slot_check_counts_t0_arrivals(tmp_path):
    text = (
        _SCHEDULER_BASE.replace("max_running_requests: 4", "max_running_requests: 2")
        + "checks: [free_batch_slot_at_t0]\n"
    )
    with pytest.raises(ValueError, match="空闲 batch slot"):
        load_suite_spec(_write(tmp_path, text))


@pytest.mark.parametrize(
    "extra",
    [
        "system_mrr",
        "paged",
        "comparison",
        "interleave",
    ],
)
def test_lockstep_rejects_scheduler_only_features(tmp_path, extra):
    base = """
name: demo
system:
  engine_mode: lockstep
  {system_extra}batching_method: fixed-batching
  caching_spec: {caching}
workload: {{id: w, count: 1, prompt_len: 8, output_len: 4}}
{tail}"""
    system_extra = "max_running_requests: 4\n  " if extra == "system_mrr" else ""
    caching = "paged-kv-cache" if extra == "paged" else "dense-kv-cache"
    tail = {
        "comparison": "comparison:\n  group_by: [workload_id]\n  baseline: {batching_method: none}\n"
        "  metrics: [{path: a.b, kind: speedup}]\n",
        "interleave": "execution: {interleave: [batching_method]}\n",
    }.get(extra, "")
    with pytest.raises((ValueError, pydantic.ValidationError)):
        load_suite_spec(
            _write(
                tmp_path,
                base.format(system_extra=system_extra, caching=caching, tail=tail),
            )
        )


def test_length_and_arrival_expansion_edge_cases():
    from mini_infra.bench.spec.common import (
        SyntheticRequestGroupSpec,
        expand_arrival,
        expand_length,
    )

    def group(**kwargs: Any) -> SyntheticRequestGroupSpec:
        return SyntheticRequestGroupSpec.model_validate(
            {"count": 4, "prompt_len": 8, "output_len": 4, **kwargs}
        )

    assert expand_length(
        SyntheticRequestGroupSpec.model_validate(
            {
                "count": 3,
                "prompt_len": {"alternating": [10, 20]},
                "output_len": 1,
            }
        ).prompt_len,
        3,
    ) == (10, 20, 10)
    ladder = group(
        prompt_len={"ladder": {"max": 4}},
        output_len={"ladder": {"max": 8, "floor": 2}},
    )
    assert expand_length(ladder.prompt_len, 4) == (1, 1, 2, 4)
    assert expand_length(ladder.output_len, 4) == (2, 2, 4, 8)
    # 与历史 make_variable_prompt_lengths / make_variable_output_budgets 的取值一致
    for max_len, floor, expected in [
        (128, 1, (16, 32, 64, 128)),
        (1, 1, (1, 1, 1, 1)),
        (64, 2, (8, 16, 32, 64)),
        (2, 2, (2, 2, 2, 2)),
    ]:
        assert (
            expand_length(
                group(prompt_len={"ladder": {"max": max_len, "floor": floor}}).prompt_len,
                4,
            )
            == expected
        )
    assert expand_arrival(group(arrival_ms={"interval": 150}).arrival_ms, 4) == (
        0.0,
        150.0,
        300.0,
        450.0,
    )
    assert expand_arrival(group(arrival_ms=5).arrival_ms, 2) == (5.0, 5.0)
    assert expand_arrival(group(arrival_ms=[0, 1, 2, 3]).arrival_ms, 4) == (
        0.0,
        1.0,
        2.0,
        3.0,
    )


def test_negative_arrival_and_unknown_length_kind_are_rejected():
    from mini_infra.bench.spec.common import SyntheticRequestGroupSpec

    with pytest.raises(ValueError, match="greater than or equal to 0"):
        SyntheticRequestGroupSpec.model_validate(
            {"count": 1, "prompt_len": 8, "output_len": 4, "arrival_ms": -1}
        )
    with pytest.raises(ValueError, match="Unable to extract tag"):
        SyntheticRequestGroupSpec.model_validate(
            {"count": 1, "prompt_len": {"zipf": 1}, "output_len": 4}
        )


def test_system_spec_caching_spec_discriminated_union():
    from mini_infra.bench.spec.common import (
        DenseCacheSpec,
        NoCacheSpec,
        PagedCacheSpec,
        SystemSpec,
    )

    # 1. 默认与标量字符串简写
    s_default = SystemSpec.model_validate(
        {"engine_mode": "lockstep", "batching_method": "fixed-batching"}
    )
    assert isinstance(s_default.caching_spec, DenseCacheSpec)
    assert s_default.caching_spec.kind == "dense-kv-cache"

    s_none = SystemSpec.model_validate(
        {
            "engine_mode": "lockstep",
            "batching_method": "fixed-batching",
            "caching_spec": "none",
        }
    )
    assert isinstance(s_none.caching_spec, NoCacheSpec)
    assert s_none.caching_spec.kind == "none"

    # 2. Paged 显式声明与默认参数
    s_paged_str = SystemSpec.model_validate(
        {
            "engine_mode": "scheduler",
            "batching_method": "continuous-batching",
            "caching_spec": "paged-kv-cache",
        }
    )
    assert isinstance(s_paged_str.caching_spec, PagedCacheSpec)
    assert s_paged_str.caching_spec.block_size == 16
    assert s_paged_str.caching_spec.num_blocks is None

    # 3. Paged 字典形式定制子 field
    s_paged_dict = SystemSpec.model_validate(
        {
            "engine_mode": "scheduler",
            "batching_method": "continuous-batching",
            "caching_spec": {
                "kind": "paged-kv-cache",
                "block_size": 32,
                "num_blocks": 64,
            },
        }
    )
    assert isinstance(s_paged_dict.caching_spec, PagedCacheSpec)
    assert s_paged_dict.caching_spec.block_size == 32
    assert s_paged_dict.caching_spec.num_blocks == 64
    assert s_paged_dict.caching_spec.kv_cache_config.block_size == 32

    # 4. 非法状态不可表达：dense-kv-cache 下传入 block_size 被拒绝
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        SystemSpec.model_validate(
            {
                "engine_mode": "scheduler",
                "batching_method": "continuous-batching",
                "caching_spec": {"kind": "dense-kv-cache", "block_size": 32},
            }
        )

    # 5. 非法状态不可表达：SystemSpec 下传入已废除的顶层 paged 字段被拒绝
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        SystemSpec.model_validate(
            {
                "engine_mode": "scheduler",
                "batching_method": "continuous-batching",
                "caching_spec": "dense-kv-cache",
                "paged": {"block_size": 16},
            }
        )


def test_system_spec_engine_mode_discriminated_union():
    from mini_infra.bench.spec.common import (
        LockstepEngineSpec,
        SchedulerEngineSpec,
        SystemSpec,
    )
    from mini_infra.bench.spec.suite import SuiteSpec

    # 1. 标量简写与字典形式
    s_lockstep = SystemSpec.model_validate(
        {"engine_mode": "lockstep", "batching_method": "fixed-batching"}
    )
    assert isinstance(s_lockstep.engine_mode, LockstepEngineSpec)
    assert s_lockstep.engine_mode.kind == "lockstep"

    s_scheduler = SystemSpec.model_validate(
        {"engine_mode": "scheduler", "batching_method": "fixed-batching"}
    )
    assert isinstance(s_scheduler.engine_mode, SchedulerEngineSpec)
    assert s_scheduler.engine_mode.kind == "scheduler"
    assert s_scheduler.scheduler_spec.max_running_requests is None

    # 2. SchedulerSpec 字典形式定制 max_running_requests
    s_scheduler_mrr = SystemSpec.model_validate(
        {
            "engine_mode": "scheduler",
            "batching_method": "continuous-batching",
            "scheduler_spec": {"max_running_requests": 8},
        }
    )
    assert isinstance(s_scheduler_mrr.engine_mode, SchedulerEngineSpec)
    assert s_scheduler_mrr.scheduler_spec.max_running_requests == 8

    # 3. 非法状态不可表达：engine_mode 下传入已迁出的 max_running_requests 被拒绝
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        SystemSpec.model_validate(
            {
                "engine_mode": {"kind": "scheduler", "max_running_requests": 8},
                "batching_method": "continuous-batching",
            }
        )

    # 4. 非法状态不可表达：SystemSpec 下传入已废除的顶层 max_running_requests 被拒绝
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        SystemSpec.model_validate(
            {
                "engine_mode": "scheduler",
                "max_running_requests": 8,
                "batching_method": "continuous-batching",
            }
        )

    # 5. SuiteSpec 下传入已废除的顶层 engine 字段被拒绝
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        SuiteSpec.model_validate(
            {
                "name": "demo",
                "engine": "scheduler",
                "system": {
                    "engine_mode": "scheduler",
                    "batching_method": "fixed-batching",
                },
                "workload": {
                    "id": "w",
                    "count": 1,
                    "prompt_len": 8,
                    "output_len": 4,
                },
            }
        )


def test_suite_and_release_cuda_graph_validation():
    """验证 cudagraph_mode 在 SuiteSpec / ReleaseSpec / Comparison 中的合法性校验与跨字段
    拒绝。"""
    from mini_infra.bench.comparison import Comparison
    from mini_infra.bench.spec import ReleaseSpec, SuiteSpec
    from mini_infra.bench.spec.suite.schema import ComparisonSpec

    # 1. scheduler + dense-kv-cache + cudagraph_mode="full-decode" 被拒绝
    with pytest.raises(ValueError, match="cuda-graph 仅支持 paged-kv-cache"):
        SuiteSpec.model_validate(
            {
                "name": "bad-dense-cg",
                "system": {
                    "engine_mode": "scheduler",
                    "batching_method": "continuous-batching",
                    "caching_spec": "dense-kv-cache",
                    "scheduler_spec": {"max_running_requests": 4},
                    "cudagraph_mode": "full-decode",
                },
                "workload": {"id": "w", "count": 1, "prompt_len": 8, "output_len": 4},
            }
        )

    # 2. scheduler + sweep.system.cudagraph_mode=["none", "piecewise"] 混配
    #    dense-kv-cache 被拒绝
    with pytest.raises(ValueError, match="cuda-graph 仅支持 paged-kv-cache"):
        SuiteSpec.model_validate(
            {
                "name": "bad-sweep-cg",
                "system": {
                    "engine_mode": "scheduler",
                    "batching_method": "continuous-batching",
                    "caching_spec": "dense-kv-cache",
                    "scheduler_spec": {"max_running_requests": 4},
                },
                "sweep": {"system": {"cudagraph_mode": ["none", "piecewise"]}},
                "workload": {"id": "w", "count": 1, "prompt_len": 8, "output_len": 4},
            }
        )

    # 3. lockstep + cudagraph_mode="full-decode" 被拒绝
    with pytest.raises(ValueError, match="lockstep suite 不支持 cudagraph_mode"):
        SuiteSpec.model_validate(
            {
                "name": "bad-lockstep-cg",
                "system": {
                    "engine_mode": "lockstep",
                    "batching_method": "fixed-batching",
                    "cudagraph_mode": "full-decode",
                },
                "workload": {"id": "w", "count": 1, "prompt_len": 8, "output_len": 4},
            }
        )

    # 4. ReleaseSpec 校验 lockstep 与 non-paged 均拒绝非 none 的 cudagraph_mode
    scales = {
        s: {"seed_salt": i, "workload": {"count": 1, "prompt_len": 8, "output_len": 4}}
        for i, s in enumerate(("small", "medium", "large"))
    }
    with pytest.raises(ValueError, match="lockstep release 不支持 cudagraph_mode"):
        ReleaseSpec.model_validate(
            {
                "default_seed": 42,
                "system": {
                    "engine_mode": "lockstep",
                    "batching_method": "fixed-batching",
                    "cudagraph_mode": "full-decode",
                },
                "scales": scales,
            }
        )
    with pytest.raises(ValueError, match="cuda-graph 仅支持 paged-kv-cache"):
        ReleaseSpec.model_validate(
            {
                "default_seed": 42,
                "system": {
                    "engine_mode": "scheduler",
                    "batching_method": "continuous-batching",
                    "caching_spec": "dense-kv-cache",
                    "scheduler_spec": {"max_running_requests": 4},
                    "cudagraph_mode": "piecewise",
                },
                "scales": scales,
            }
        )

    # 5. Comparison baseline.cudagraph_mode 非法值被拒绝
    bad_comp = ComparisonSpec.model_validate(
        {
            "metrics": [{"path": "schedule_metrics.makespan_ms", "kind": "speedup"}],
            "group_by": ["workload_id"],
            "baseline": {"cudagraph_mode": False},
        }
    )
    with pytest.raises(ValueError, match="baseline.cudagraph_mode 必须是合法模式字符串"):
        Comparison.from_spec(bad_comp)


def test_slo_spec_validation_lockstep_rejection_and_builtin_pareto_suites(tmp_path):
    """验证 SloSpec 校验、lockstep 拒绝 slo 及两套标准 Pareto/QPS 扫描套件。"""
    from mini_infra.bench.slo import SloTarget

    # 1. 合法 slo 声明 + BenchmarkSuite.from_spec 降级
    ok_yaml = _SCHEDULER_BASE + "slo:\n  ttft_ms: 1000\n  tpot_ms: 50.5\n"
    loaded = load_suite_spec(_write(tmp_path, ok_yaml))
    assert loaded.spec.slo is not None
    assert loaded.spec.slo.ttft_ms == 1000.0
    assert loaded.spec.slo.tpot_ms == 50.5
    suite = BenchmarkSuite.from_spec(loaded)
    assert suite.slo == SloTarget(ttft_ms=1000.0, tpot_ms=50.5)
    # 无 spec_info 时 to_dict 一并导出 slo
    no_info = BenchmarkSuite(
        name="demo",
        engine="scheduler",
        cases=suite.cases,
        warmup=0,
        repeats=1,
        slo=suite.slo,
    )
    assert no_info.to_dict()["slo"] == {"ttft_ms": 1000.0, "tpot_ms": 50.5}

    # 2. 非法 slo 声明被加载边界拒绝
    for bad_slo, msg in (
        ("slo: {}\n", "至少需要声明"),
        ("slo:\n  ttft_ms: 0\n", "greater than 0"),
        ("slo:\n  tpot_ms: -10\n", "greater than 0"),
        ("slo:\n  ttft_ms: true\n", "valid number"),
        ("slo:\n  ttft_ms: '500'\n", "valid number"),
        ("slo:\n  ttft_ms: 500\n  extra_field: 1\n", "Extra inputs"),
    ):
        with pytest.raises((ValueError, pydantic.ValidationError), match=msg):
            load_suite_spec(_write(tmp_path, _SCHEDULER_BASE + bad_slo))

    # 3. lockstep 显式拒绝 slo
    lockstep_slo = (
        "name: demo\n"
        "system: {engine_mode: lockstep, batching_method: fixed-batching, "
        "caching_spec: dense-kv-cache}\n"
        "workload: {id: w, count: 1, prompt_len: 8, output_len: 4}\n"
        "slo: {ttft_ms: 500}\n"
    )
    with pytest.raises(ValueError, match="lockstep suite 不支持 slo"):
        load_suite_spec(_write(tmp_path, lockstep_slo))

    # 4. 内置两套 Pareto / QPS 扫描套件正确展开且挂载 SLO 与 Comparison
    pareto_suite = get_benchmark_suite("scheduler", "concurrency-pareto-serving")
    assert len(pareto_suite.cases) == 6
    assert pareto_suite.slo == SloTarget(ttft_ms=1000.0, tpot_ms=50.0)
    assert sorted({c.key.max_running_requests for c in pareto_suite.cases}) == [
        1,
        2,
        4,
        8,
        16,
        32,
    ]
    assert all(
        c.key.cudagraph_mode.value == "full-and-piecewise"
        and c.key.batching_policy == "ragged-batch"
        for c in pareto_suite.cases
    )
    assert pareto_suite.comparison is not None
    assert any(
        m.path == "slo_metrics.goodput_tok_s" for m in pareto_suite.comparison.metrics
    )

    cp_vs_rb_pareto = get_benchmark_suite(
        "scheduler", "chunked-prefill-vs-ragged-batch-pareto"
    )
    assert len(cp_vs_rb_pareto.cases) == 12
    assert cp_vs_rb_pareto.slo == SloTarget(ttft_ms=1000.0, tpot_ms=50.0)
    assert sorted({c.key.max_running_requests for c in cp_vs_rb_pareto.cases}) == [
        1,
        2,
        4,
        8,
        16,
        32,
    ]
    assert {c.key.batching_policy for c in cp_vs_rb_pareto.cases} == {
        "chunked-prefill",
        "ragged-batch",
    }
    assert cp_vs_rb_pareto.comparison is not None
    assert any(
        m.path == "slo_metrics.goodput_tok_s" for m in cp_vs_rb_pareto.comparison.metrics
    )

    qps_suite = get_benchmark_suite("scheduler", "arrival-rate-slo-sweep")
    assert len(qps_suite.cases) == 5
    assert qps_suite.slo == SloTarget(ttft_ms=1000.0, tpot_ms=50.0)
    assert [c.workload_id for c in qps_suite.cases] == [
        "poisson_interval_400ms",
        "poisson_interval_200ms",
        "poisson_interval_100ms",
        "poisson_interval_50ms",
        "poisson_interval_20ms",
    ]
    assert qps_suite.comparison is not None
    assert any(
        m.path == "slo_metrics.attainment_rate" for m in qps_suite.comparison.metrics
    )


def test_discover_suite_specs_by_category(tmp_path):
    """验证 discover_suite_specs 按 category（ablation/serving）发现并跳过 `_bases/` 与
    `release/{lockstep,scheduler}.yaml`。"""
    sched_ablation = discover_suite_specs("scheduler", category="ablation")
    sched_serving = discover_suite_specs("scheduler", category="serving")
    sched_all = discover_suite_specs("scheduler")
    assert set(sched_serving) == {
        "arrival-rate-slo-sweep",
        "concurrency-pareto-serving",
    }
    assert "chunked-prefill-vs-ragged-batch" in sched_ablation
    assert "chunked-prefill-vs-ragged-batch-pareto" in sched_ablation
    assert set(sched_all) == set(sched_ablation) | set(sched_serving)
    assert "serial-vs-fixed-batch-throughput" in discover_suite_specs(
        "lockstep", category="ablation"
    )
    assert discover_suite_specs("lockstep", category="serving") == {}

    (tmp_path / "release" / "serving").mkdir(parents=True)
    (tmp_path / "release" / "scheduler.yaml").write_text("x: 1\n", encoding="utf-8")
    (tmp_path / "ablation" / "lockstep").mkdir(parents=True)
    (tmp_path / "ablation" / "scheduler" / "_bases").mkdir(parents=True)
    (tmp_path / "ablation" / "scheduler" / "_bases" / "ignored.yaml").write_text(
        "x: 1\n", encoding="utf-8"
    )
    (tmp_path / "ablation" / "lockstep" / "l-suite.yaml").write_text(
        "name: l-suite\n", encoding="utf-8"
    )
    (tmp_path / "ablation" / "scheduler" / "a-suite.yaml").write_text(
        "name: a-suite\n", encoding="utf-8"
    )
    (tmp_path / "release" / "serving" / "s-suite.yaml").write_text(
        "name: s-suite\n", encoding="utf-8"
    )
    assert set(discover_suite_specs("lockstep", tmp_path)) == {"l-suite"}
    assert set(discover_suite_specs("scheduler", tmp_path, category="ablation")) == {
        "a-suite"
    }
    assert set(discover_suite_specs("scheduler", tmp_path, category="serving")) == {
        "s-suite"
    }
    assert set(discover_suite_specs("scheduler", tmp_path)) == {"a-suite", "s-suite"}
