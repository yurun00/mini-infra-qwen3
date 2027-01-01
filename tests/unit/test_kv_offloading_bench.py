"""Phase 2 评测体系 KV Cache Offloading 端到端单测（纯 CPU 毫秒级）。

覆盖：
1. CaseDimension / CaseKey / BenchmarkCase 的 kv_offload_* 维度、向后兼容与校验；
2. 组级多前缀合成负载（SyntheticRequestGroupSpec / SyntheticPrompts / make_sequences）；
3. KVOffloadingSpec 在 SuiteSpec / ReleaseSpec / BenchmarkSuite.from_spec 的继承与校验；
4. tiny 模型真实 run_suite（L1 挤出 -> L2 命中）、format_table、compute_comparisons、
   bench scheduler case CLI 与 release 命令构建。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from pydantic import TypeAdapter, ValidationError

from mini_infra.bench.cases import (
    BenchmarkCase,
    CaseDimension,
    CaseKey,
    SharedPrefix,
    SyntheticPrompts,
    WorkloadProfile,
)
from mini_infra.bench.comparison import compute_comparisons
from mini_infra.bench.correctness import CorrectnessReport, check_correctness
from mini_infra.bench.result.schema import AnyBenchmarkRecord
from mini_infra.bench.scheduler.format import format_table
from mini_infra.bench.scheduler.plan import RunPhase, build_scheduler_run_plan
from mini_infra.bench.scheduler.run_suite import run_suite
from mini_infra.bench.spec import (
    KVOffloadingSpec,
    ReleaseSpec,
    SharedPrefixSpec,
    SuiteSpec,
    expand_suite_spec,
    load_suite_spec,
    parse_set_args,
)
from mini_infra.bench.spec.common.schema import (
    SyntheticRequestGroupSpec,
)
from mini_infra.bench.suite import BenchmarkSuite
from mini_infra.bench.synthetic import make_sequences
from mini_infra.cli import build_parser
from mini_infra.cli.commands.bench import scheduler as sched_cmd
from mini_infra.cli.commands.bench.release import (
    _build_scheduler_case_cmd,
    engine_config_to_suite_set_args,
)
from mini_infra.config import (
    BatchingMethod,
    CudaGraphMode,
    EngineConfig,
    KVOffloadingConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
)
from mini_infra.verification.smoke import build_tiny_model, save_model_dir
from mini_infra.worker import open_resource_pool


@pytest.fixture(scope="module")
def tiny_model_config(tmp_path_factory: pytest.TempPathFactory):
    model_dir = tmp_path_factory.mktemp("kv_offload_bench_tiny") / "tiny_model"
    return save_model_dir(build_tiny_model(), model_dir)


def test_case_key_kv_offloading_dimensions_and_compat() -> None:
    """验证 CaseKey 的 kv_offload_* 维度、默认向后兼容、序列化对偶与非法校验。"""
    assert (
        CaseDimension.from_str("kv_offload_cpu_blocks")
        == CaseDimension.KV_OFFLOAD_CPU_BLOCKS
    )
    assert (
        CaseDimension.from_str("kv_offload_sync_load_max_blocks")
        == CaseDimension.KV_OFFLOAD_SYNC_LOAD_MAX_BLOCKS
    )

    # 未启用 offloading 时，canonical_id 与 to_dict 零变化
    base_key = CaseKey(
        workload_id="l2_hit",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=2,
        block_size=16,
        prefix_caching=True,
        batching_policy="ragged-batch",
        token_budget=128,
    )
    assert "offload_cpu=" not in base_key.canonical_id
    assert "kv_offload_cpu_blocks" not in base_key.to_dict()
    assert "kv_offload_sync_load_max_blocks" not in base_key.to_dict()
    assert base_key.engine_config.kv_offloading_config is None
    assert CaseKey.from_dict(base_key.to_dict()) == base_key

    # 启用 offloading（默认 sync_load_max_blocks 归一化为 0）
    async_case = BenchmarkCase(
        workload_profile=WorkloadProfile(
            "l2_hit", SyntheticPrompts((32, 32)), (4, 4), (0.0, 0.0)
        ),
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=16, is_prefix_caching_enabled=True),
        scheduler_config=SchedulerConfig(
            max_running_requests=2, batching_policy=RaggedBatchConfig(128)
        ),
        kv_offloading_config=KVOffloadingConfig(num_cpu_blocks=64),
    )
    async_key = async_case.key
    manual_key = CaseKey(
        workload_id="l2_hit",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=2,
        block_size=16,
        prefix_caching=True,
        batching_policy="ragged-batch",
        token_budget=128,
        kv_offload_cpu_blocks=64,
    )
    assert async_key == manual_key
    assert async_key.kv_offload_sync_load_max_blocks == 0
    assert async_key.canonical_id.endswith("/offload_cpu=64")
    assert "sync_load_max=" not in async_key.canonical_id
    assert async_key.abbreviated_engine_config == "paged+pc+cb+ragged+offload"
    assert "offload_cpu=64" in async_key.abbreviated_display_name
    assert async_key.engine_config.kv_offloading_config == KVOffloadingConfig(64)
    assert CaseKey.from_dict(async_key.to_dict()) == async_key

    # 非零 sync_load_max_blocks 生成独立 canonical_id 与缩写展示
    sync_key = CaseKey(
        workload_id="l2_hit",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=2,
        block_size=16,
        prefix_caching=True,
        batching_policy="ragged-batch",
        token_budget=128,
        kv_offload_cpu_blocks=64,
        kv_offload_sync_load_max_blocks=8,
    )
    assert sync_key != async_key
    assert sync_key.canonical_id.endswith("/offload_cpu=64/sync_load_max=8")
    assert "sync_max=8" in sync_key.abbreviated_display_name
    assert sync_key.engine_config.kv_offloading_config == KVOffloadingConfig(
        64, sync_load_max_blocks=8
    )
    assert CaseKey.from_dict(sync_key.to_dict()) == sync_key

    # 非法组合校验（跨字段共现由 CaseKey 拦截，数值范围由 EngineConfig 拦截）
    with pytest.raises(ValueError, match="kv_offload_cpu_blocks"):
        CaseKey(
            workload_id="bad",
            kv_offload_sync_load_max_blocks=4,
        )
    with pytest.raises(ValueError, match="必须大于 0"):
        _ = CaseKey(workload_id="bad", kv_offload_cpu_blocks=0).engine_config
    with pytest.raises(ValueError, match="不能小于 0"):
        _ = CaseKey(
            workload_id="bad",
            kv_offload_cpu_blocks=16,
            kv_offload_sync_load_max_blocks=-1,
        ).engine_config


def test_multi_prefix_synthetic_prompts_and_workload_validation() -> None:
    """验证组级多前缀合成负载（SharedPrefix / SharedPrefixSpec）的校验、合并与确定性
    跨组复用。"""
    p_a16 = SharedPrefix("tenant_a", 16)
    p_a12 = SharedPrefix("tenant_a", 12)
    p_b16 = SharedPrefix("tenant_b", 16)

    g_cold = SyntheticPrompts(prompt_lens=(20,), shared_prefixes=(p_a16,))
    g_evictor = SyntheticPrompts(prompt_lens=(16, 16))
    g_warm = SyntheticPrompts(
        prompt_lens=(20, 24),
        shared_prefixes=(p_a16, p_a12),
    )
    g_other = SyntheticPrompts(prompt_lens=(20,), shared_prefixes=(p_b16,))

    merged = SyntheticPrompts.from_parts([g_cold, g_evictor, g_warm, g_other])
    assert merged.prompt_lens == (20, 16, 16, 20, 24, 20)
    assert merged.shared_prefixes == (p_a16, None, None, p_a16, p_a12, p_b16)

    seqs = make_sequences(
        merged.prompt_lens, vocab_size=5000, shared_prefixes=merged.shared_prefixes
    )
    # 同 prefix_id 跨过无关 evictor 组精确共享前缀，不同后缀相互独立
    assert seqs[0][:16] == seqs[3][:16]
    assert seqs[0][16:] != seqs[3][16:]
    # 同 prefix_id 较短前缀是较长前缀的严格前缀
    assert seqs[4][:12] == seqs[0][:12]
    # 无共享前缀组与不同 prefix_id 彼此隔离
    assert seqs[1][:16] != seqs[0][:16]
    assert seqs[5][:16] != seqs[0][:16]

    # 校验异常分支
    with pytest.raises(ValueError, match="非空白字符串"):
        SharedPrefix("   ", 8)
    with pytest.raises(ValueError, match="必须大于 0"):
        SharedPrefix("tenant_a", 0)
    with pytest.raises(ValueError, match="不能大于 prompt_lens"):
        SyntheticPrompts(prompt_lens=(12,), shared_prefixes=(p_a16,))
    with pytest.raises(ValueError, match="shared_prefixes 长度"):
        SyntheticPrompts(prompt_lens=(16, 16), shared_prefixes=(p_a16,))
    with pytest.raises(ValidationError):
        SharedPrefixSpec(id="a", length=0)
    with pytest.raises(ValidationError):
        SharedPrefixSpec(id="   ", length=8)
    assert SyntheticRequestGroupSpec(
        count=1,
        prompt_len=16,
        output_len=4,
        shared_prefix=SharedPrefixSpec(id="a", length=8),
    ).shared_prefix == SharedPrefixSpec(id="a", length=8)


def test_suite_and_release_spec_kv_offloading_validation_and_inheritance(
    tmp_path: Path,
) -> None:
    """验证 KVOffloadingSpec 在 SuiteSpec / ReleaseSpec 中的展开、继承、组合校验与
    lockstep 拒绝。"""
    suite_yaml = tmp_path / "kv-offload-test.yaml"
    suite_yaml.write_text(
        """
name: kv-offload-test
execution:
  warmup: 0
  repeats: 1
  interleave: [kv_offload_cpu_blocks, kv_offload_sync_load_max_blocks]
system:
  engine_mode: scheduler
  batching_method: continuous-batching
  caching_spec: {kind: paged-kv-cache, block_size: 4, num_blocks: 8, prefix_caching: true}
  scheduler_spec:
    max_running_requests: 1
    batching_policy: {kind: ragged-batch, token_budget: 32}
  kv_offloading_spec: {num_cpu_blocks: 32, sync_load_max_blocks: 0}
sweep:
  system:
    kv_offloading_spec:
      - null
      - {sync_load_max_blocks: 100}
      - {sync_load_max_blocks: 0}
workload:
  id: l1_evict_l2_hit
  groups:
    - {name: cold, count: 1, prompt_len: 16, shared_prefix: {id: tenant_a, length: 12}, output_len: 2}
    - {name: evictor, count: 1, prompt_len: 20, output_len: 1}
    - {name: warm, count: 1, prompt_len: 16, shared_prefix: {id: tenant_a, length: 12}, output_len: 2}
comparison:
  group_by: [workload_id]
  baseline: {kv_offload_cpu_blocks: null}
  metrics:
    - {path: schedule_metrics.num_computed_prompt_tokens, kind: reduction, name: computed-prompt}
""",
        encoding="utf-8",
    )

    loaded = load_suite_spec(suite_yaml)
    suite = BenchmarkSuite.from_spec(loaded)
    assert len(suite) == 3
    assert [
        (c.key.kv_offload_cpu_blocks, c.key.kv_offload_sync_load_max_blocks)
        for c in suite.cases
    ] == [(None, None), (32, 100), (32, 0)]
    assert suite.interleave == (
        CaseDimension.KV_OFFLOAD_CPU_BLOCKS,
        CaseDimension.KV_OFFLOAD_SYNC_LOAD_MAX_BLOCKS,
    )
    prof = suite.cases[0].workload_profile
    assert isinstance(prof.prompt_source, SyntheticPrompts)
    assert prof.prompt_source.shared_prefixes == (
        SharedPrefix("tenant_a", 12),
        None,
        SharedPrefix("tenant_a", 12),
    )
    plan = build_scheduler_run_plan(
        suite.cases, warmup=0, repeats=1, interleave=suite.interleave
    )
    assert len(plan) == 3
    assert all(p.phase is RunPhase.MEASURE for p in plan)

    # 非法组合：未开启 prefix_caching 被 EngineConfig 委托拒绝
    with pytest.raises(ValidationError, match="prefix caching"):
        SuiteSpec.model_validate(
            {
                "name": "bad-no-pc",
                "system": {
                    "engine_mode": "scheduler",
                    "batching_method": "continuous-batching",
                    "caching_spec": {"kind": "paged-kv-cache", "prefix_caching": False},
                    "scheduler_spec": {
                        "max_running_requests": 1,
                        "batching_policy": {"kind": "ragged-batch", "token_budget": 16},
                    },
                    "kv_offloading_spec": {"num_cpu_blocks": 16},
                },
                "workload": {"id": "w", "count": 1, "prompt_len": 8, "output_len": 2},
            }
        )

    # 非法组合：kv_offloading_spec 缺 num_cpu_blocks
    with pytest.raises(ValidationError, match="num_cpu_blocks"):
        SuiteSpec.model_validate(
            {
                "name": "bad-no-cpu-blocks",
                "system": {
                    "engine_mode": "scheduler",
                    "batching_method": "continuous-batching",
                    "caching_spec": {"kind": "paged-kv-cache", "prefix_caching": True},
                    "scheduler_spec": {
                        "max_running_requests": 1,
                        "batching_policy": {"kind": "ragged-batch", "token_budget": 16},
                    },
                    "kv_offloading_spec": {"sync_load_max_blocks": 2},
                },
                "workload": {"id": "w", "count": 1, "prompt_len": 8, "output_len": 2},
            }
        )

    # lockstep suite / release 显式拒绝 kv_offloading_spec
    with pytest.raises(ValidationError, match="lockstep suite 不支持 kv_offloading_spec"):
        SuiteSpec.model_validate(
            {
                "name": "bad-lockstep",
                "system": {
                    "engine_mode": "lockstep",
                    "batching_method": "fixed-batching",
                    "caching_spec": "dense-kv-cache",
                    "kv_offloading_spec": {"num_cpu_blocks": 16},
                },
                "workload": {"id": "w", "count": 1, "prompt_len": 8, "output_len": 2},
            }
        )
    with pytest.raises(
        ValidationError, match="lockstep release 不支持 kv_offloading_spec"
    ):
        ReleaseSpec.model_validate(
            {
                "default_seed": 42,
                "system": {
                    "engine_mode": "lockstep",
                    "batching_method": "fixed-batching",
                    "caching_spec": "dense-kv-cache",
                    "kv_offloading_spec": {"num_cpu_blocks": 16},
                },
                "scales": {
                    scale: {
                        "seed_salt": idx,
                        "workload": {"count": 1, "prompt_len": 8, "output_len": 2},
                    }
                    for idx, scale in enumerate(("small", "medium", "large"))
                },
            }
        )
    assert KVOffloadingSpec(num_cpu_blocks=16).kv_offloading_config == (
        KVOffloadingConfig(16)
    )
    assert len(expand_suite_spec(loaded.spec)) == 3


def test_e2e_run_suite_format_table_and_comparisons_with_kv_offloading(
    tmp_path: Path, tiny_model_config
) -> None:
    """用 tiny CPU 模型端到端执行多前缀 L1 挤出 -> L2 命中套件，验证 run_suite、
    format_table 与 compute_comparisons 全链路贯通。"""
    suite_yaml = tmp_path / "kv-offload-e2e.yaml"
    suite_yaml.write_text(
        """
name: kv-offload-e2e
execution:
  warmup: 0
  repeats: 1
  interleave: [kv_offload_cpu_blocks]
system:
  engine_mode: scheduler
  batching_method: continuous-batching
  caching_spec: {kind: paged-kv-cache, block_size: 4, num_blocks: 6, prefix_caching: true}
  scheduler_spec:
    max_running_requests: 1
    batching_policy: {kind: ragged-batch, token_budget: 32}
sweep:
  system:
    kv_offloading_spec:
      - null
      - {num_cpu_blocks: 32}
workload:
  id: l1_evict_l2_hit
  groups:
    - {name: cold, count: 1, prompt_len: 14, shared_prefix: {id: tenant_a, length: 12}, output_len: 2}
    - {name: evictor, count: 1, prompt_len: 20, output_len: 1}
    - {name: warm, count: 1, prompt_len: 14, shared_prefix: {id: tenant_a, length: 12}, output_len: 2}
comparison:
  group_by: [workload_id]
  baseline: {kv_offload_cpu_blocks: null}
  metrics:
    - {path: schedule_metrics.num_computed_prompt_tokens, kind: reduction, name: computed-prompt}
""",
        encoding="utf-8",
    )

    suite = BenchmarkSuite.from_spec(load_suite_spec(suite_yaml))
    with open_resource_pool():
        results = run_suite(
            model_config=tiny_model_config,
            device=torch.device("cpu"),
            suite=suite,
        )

    assert len(results) == 2
    baseline_res, offload_res = results
    assert baseline_res.offloading_metrics is None
    assert offload_res.offloading_metrics is not None
    assert offload_res.offloading_metrics.initial_offload_hit_tokens.mean == 12.0
    assert (
        offload_res.schedule_metrics.num_computed_prompt_tokens.mean
        < baseline_res.schedule_metrics.num_computed_prompt_tokens.mean
    )

    # 终端表格仅在包含 offloading 用例时渲染 _OFFLOADING_COLUMNS
    table_base_only = format_table([baseline_res], suite_name=suite.name)
    assert "cpu_blocks" not in table_base_only
    table_with_offload = format_table(results, suite_name=suite.name)
    for col in (
        "cpu_blocks",
        "l2_hit_rate",
        "loaded_blk",
        "stored_blk",
        "load_gb_s",
        "store_gb_s",
        "wait_ms",
        "hidden_pct",
        "overlapped",
    ):
        assert col in table_with_offload

    # 对比计算与摘要格式化
    assert suite.comparison is not None
    comparisons = compute_comparisons(results, suite.comparison)
    assert len(comparisons) == 1
    summary = comparisons[0].format_summary()
    assert "offload_cpu=32" in summary
    assert comparisons[0].candidate_value < comparisons[0].baseline_value

    # 验证单向参数回退场景（baseline 含 num_blocks 与 sync_max，candidate 回退默认）
    # 不丢信息
    from mini_infra.bench.comparison import ComparisonResult, MetricKind

    reverted_summary = ComparisonResult(
        baseline_key=CaseKey(
            workload_id="l2_hit",
            caching_method="paged-kv-cache",
            batching_method=BatchingMethod.CONTINUOUS,
            max_running_requests=2,
            block_size=16,
            num_blocks=64,
            prefix_caching=True,
            batching_policy="ragged-batch",
            token_budget=128,
            kv_offload_cpu_blocks=32,
            kv_offload_sync_load_max_blocks=8,
        ),
        candidate_key=CaseKey(
            workload_id="l2_hit",
            caching_method="paged-kv-cache",
            batching_method=BatchingMethod.CONTINUOUS,
            max_running_requests=2,
            block_size=16,
            prefix_caching=True,
            batching_policy="ragged-batch",
            token_budget=128,
            kv_offload_cpu_blocks=32,
        ),
        metric_path="schedule_metrics.makespan_ms",
        metric_name="makespan",
        kind=MetricKind.SPEEDUP,
        baseline_value=100.0,
        candidate_value=80.0,
        ratio=0.8,
        relative_delta=-0.2,
    ).format_summary()
    assert "vs baseline (num_blocks=64, sync_max=8)" in reverted_summary


def test_bench_scheduler_case_cli_and_release_helpers_for_kv_offloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_model_config
) -> None:
    """验证 bench scheduler case CLI、check_correctness 守门与 release 透传支持
    KVOffloadingConfig。"""
    parser = build_parser()

    # 1. 孤立非零 --kv-offload-sync-load-max-blocks 报错
    bad_args = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "dev",
            "--caching-method",
            "paged-kv-cache",
            "--prefix-caching",
            "enabled",
            "--batching-method",
            "continuous-batching",
            "--batching-policy",
            "ragged-batch",
            "--token-budget",
            "32",
            "--kv-offload-sync-load-max-blocks",
            "4",
        ]
    )
    with pytest.raises(ValueError, match="--kv-offload-cpu-blocks"):
        sched_cmd.handle_case(bad_args)

    # 2. update_golden 拒绝 kv_offloading_config
    offload_cfg = EngineConfig(
        PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=2, batching_policy=RaggedBatchConfig(32)
        ),
        kv_offloading_config=KVOffloadingConfig(16, sync_load_max_blocks=2),
    )
    with pytest.raises(ValueError, match="golden 基准不能由 kv offloading 生成"):
        check_correctness(
            tiny_model_config,
            object(),  # type: ignore[arg-type]
            offload_cfg,
            torch.device("cpu"),
            update_golden=True,
        )

    # 3. 端到端 CPU handle_case 落盘并通过 AnyBenchmarkRecord Schema 校验
    monkeypatch.setattr(sched_cmd, "require_cuda", lambda: torch.device("cpu"))
    monkeypatch.setattr(sched_cmd, "Qwen3Tokenizer", lambda _dir: object())
    monkeypatch.setattr(
        sched_cmd,
        "check_correctness",
        lambda *a, **kw: CorrectnessReport(checked=True, passed=True, match_ratio=1.0),
    )
    monkeypatch.setattr(
        sched_cmd, "gpu_info", lambda _dev: {"gpu": "CPU", "torch": torch.__version__}
    )

    out_path = tmp_path / "offload_case.json"
    args = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--model",
            tiny_model_config.model,
            "--tag",
            "offload-dev",
            "--caching-method",
            "paged-kv-cache",
            "--block-size",
            "4",
            "--prefix-caching",
            "enabled",
            "--batching-method",
            "continuous-batching",
            "--batching-policy",
            "ragged-batch",
            "--token-budget",
            "32",
            "--kv-offload-cpu-blocks",
            "16",
            "--kv-offload-sync-load-max-blocks",
            "2",
            "--request-count",
            "2",
            "--prompt-length",
            "8",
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
    raw = json.loads(out_path.read_text(encoding="utf-8"))
    rec = TypeAdapter(AnyBenchmarkRecord).validate_python(raw)
    case_rec = rec.cases[0]
    assert case_rec.kv_offloading_config is not None
    assert case_rec.kv_offloading_config.num_cpu_blocks == 16
    assert case_rec.kv_offloading_config.sync_load_max_blocks == 2
    assert case_rec.offloading_metrics is not None
    assert case_rec.offloading_metrics.num_cpu_blocks == 16

    # 4. release 辅助透传 --kv-offload-* 与 --set system.kv_offloading_spec
    set_args = engine_config_to_suite_set_args(offload_cfg)
    raw_pairs = [set_args[i + 1] for i in range(0, len(set_args), 2)]
    overrides = parse_set_args(raw_pairs)
    loaded_conc = load_suite_spec(
        Path("benchmarks/specs/release/serving/concurrency-pareto-serving.yaml"),
        overrides,
    )
    for cs in loaded_conc.cases:
        assert cs.kv_offloading_spec is not None
        assert cs.kv_offloading_spec.kv_offloading_config == KVOffloadingConfig(
            16, sync_load_max_blocks=2
        )

    cmd = _build_scheduler_case_cmd(
        WorkloadProfile("w", SyntheticPrompts((8, 8)), (2, 2), (0.0, 0.0)),
        tag="v0.16.0",
        release_feature="kv offloading",
        config=offload_cfg,
        max_running_requests=2,
        block_size=4,
    )
    assert "--kv-offload-cpu-blocks" in cmd
    assert cmd[cmd.index("--kv-offload-cpu-blocks") + 1] == "16"
    assert "--kv-offload-sync-load-max-blocks" in cmd
    assert cmd[cmd.index("--kv-offload-sync-load-max-blocks") + 1] == "2"


def _simulate_offloading_case(case: BenchmarkCase) -> dict[str, object]:
    """在纯 CPU 调度器上模拟单个 KV Offloading 用例，验证 L1/L2 命中、sync/async 负载、
    抢占重算与 CPU LRU 淘汰等物理不变量。"""
    from mini_infra.core import IterationScheduler, prepare_schedule
    from mini_infra.core.block_manager import infer_num_blocks_in_pool
    from mini_infra.core.kv_connector import OffloadingConnectorScheduler
    from mini_infra.kv_transfer import KVConnectorOutput

    reqs = case.workload_profile.to_payload(vocab_size=32000)
    cfg = case.engine_config
    assert isinstance(cfg.kv_cache_config, PagedCacheConfig)
    assert cfg.scheduler_config.max_running_requests is not None
    mrr = cfg.scheduler_config.max_running_requests
    bs = cfg.kv_cache_config.block_size
    num_blocks = (
        cfg.kv_cache_config.num_blocks
        if cfg.kv_cache_config.num_blocks is not None
        else infer_num_blocks_in_pool(reqs, mrr, bs)
    )
    sched = IterationScheduler(cfg, mrr, num_blocks)
    states, arrival_queue, clock_ms = prepare_schedule(reqs, mrr)
    preemptions = 0
    recomputed = 0
    inflight_loads: list[int] = []
    inflight_stores: list[int] = []

    while arrival_queue or sched.has_unfinished_requests:
        sched.add_requests(arrival_queue.pop_arrived(clock_ms))
        out = sched.schedule(clock_ms)
        if out is None:
            clock_ms = arrival_queue.next_arrival_ms()
            continue
        preemptions += len(out.preempted_request_ids)
        recomputed += out.num_recomputed_tokens
        fin_loads = list(inflight_loads)
        fin_stores = list(inflight_stores)
        inflight_loads.clear()
        inflight_stores.clear()
        meta = out.kv_connector_metadata
        if meta is not None:
            for load_job in meta.load_jobs:
                if not load_job.is_async:
                    fin_loads.append(load_job.job_id)
                else:
                    inflight_loads.append(load_job.job_id)
            for store_job in meta.store_jobs:
                inflight_stores.append(store_job.job_id)
        if not out.scheduled_items and not fin_loads and not fin_stores:
            fin_loads.extend(inflight_loads)
            inflight_loads.clear()
            fin_stores.extend(inflight_stores)
            inflight_stores.clear()
        kv_out = KVConnectorOutput(
            finished_load_job_ids=tuple(fin_loads),
            finished_store_job_ids=tuple(fin_stores),
        )
        sampled = [(7,) for item in out.scheduled_items if item.should_sample]
        clock_ms += 5.0 if out.scheduled_items else 0.5
        sched.commit_step(
            out,
            sampled,
            clock_ms,
            eos_token_id=-1,
            stop_on_eos=False,
            kv_connector_output=kv_out,
        )

    conn = sched.kv_connector
    sync_loads = 0
    async_loads = 0
    loaded_blocks = 0
    evicted_cpu_blocks = 0
    if isinstance(conn, OffloadingConnectorScheduler):
        sync_loads = conn.stats.num_sync_load_jobs
        async_loads = conn.stats.num_async_load_jobs
        loaded_blocks = conn.offloading_manager.stats.num_loaded_blocks
        evicted_cpu_blocks = conn.offloading_manager.stats.num_evicted_cpu_blocks
    return {
        "preemptions": preemptions,
        "recomputed": recomputed,
        "l1_hits": [s.initial_prefix_cache_hit_tokens for s in states],
        "l2_hits": [s.initial_external_cache_hit_tokens for s in states],
        "sync_loads": sync_loads,
        "async_loads": async_loads,
        "loaded_blocks": loaded_blocks,
        "evicted_cpu_blocks": evicted_cpu_blocks,
    }


def test_builtin_kv_offloading_ablation_suites_structure_and_invariants() -> None:
    """验证 4 套内置 KV Offloading 消融 YAML 套件的展开、排期、对比契约与调度物理不
    变量。"""
    from mini_infra.bench.suite import get_benchmark_suite

    # 1. kv-offloading-l1-eviction-l2-hit：双租户交替 100% 挤出 L1，4 次回访全命中 L2
    s_hit = get_benchmark_suite("scheduler", "kv-offloading-l1-eviction-l2-hit")
    assert len(s_hit.cases) == 2
    assert s_hit.interleave == (CaseDimension.KV_OFFLOAD_CPU_BLOCKS,)
    assert s_hit.comparison is not None
    assert s_hit.comparison.baseline == {CaseDimension.KV_OFFLOAD_CPU_BLOCKS: None}
    assert [c.key.kv_offload_cpu_blocks for c in s_hit.cases] == [None, 512]
    hit_base = _simulate_offloading_case(s_hit.cases[0])
    hit_off = _simulate_offloading_case(s_hit.cases[1])
    assert hit_base["l1_hits"] == [0] * 6 and hit_base["l2_hits"] == [0] * 6
    assert hit_off["l1_hits"] == [0] * 6
    assert hit_off["l2_hits"] == [0, 0, 2048, 2048, 2048, 2048]
    assert hit_off["sync_loads"] == 4 and hit_off["async_loads"] == 0
    assert hit_off["evicted_cpu_blocks"] == 0

    # 2. kv-offloading-sync-vs-async-load：单变量对照 sync_load vs async_load
    s_async = get_benchmark_suite("scheduler", "kv-offloading-sync-vs-async-load")
    assert len(s_async.cases) == 2
    assert s_async.interleave == (CaseDimension.KV_OFFLOAD_SYNC_LOAD_MAX_BLOCKS,)
    assert s_async.comparison is not None
    assert s_async.comparison.baseline == {
        CaseDimension.KV_OFFLOAD_SYNC_LOAD_MAX_BLOCKS: 10000
    }
    assert [c.key.kv_offload_sync_load_max_blocks for c in s_async.cases] == [10000, 0]
    sim_sync = _simulate_offloading_case(s_async.cases[0])
    sim_async = _simulate_offloading_case(s_async.cases[1])
    assert sim_sync["l1_hits"] == [0] * 11 and sim_async["l1_hits"] == [0] * 11
    expected_l2 = [0, 0, 0, 0, 0, 0, 0, 2048, 2048, 2048, 2048]
    assert sim_sync["l2_hits"] == expected_l2 and sim_async["l2_hits"] == expected_l2
    assert sim_sync["sync_loads"] == 4 and sim_sync["async_loads"] == 0
    assert sim_async["sync_loads"] == 0 and sim_async["async_loads"] == 4

    # 3. kv-offloading-preemption-capacity-pressure：230/320 压力触发抢占 + null 负对照
    s_pre = get_benchmark_suite("scheduler", "kv-offloading-preemption-capacity-pressure")
    assert len(s_pre.cases) == 6
    assert s_pre.interleave == (CaseDimension.KV_OFFLOAD_CPU_BLOCKS,)
    assert s_pre.comparison is not None
    assert s_pre.comparison.group_by == (
        CaseDimension.WORKLOAD_ID,
        CaseDimension.NUM_BLOCKS,
    )
    assert s_pre.comparison.baseline == {CaseDimension.KV_OFFLOAD_CPU_BLOCKS: None}
    assert [(c.key.num_blocks, c.key.kv_offload_cpu_blocks) for c in s_pre.cases] == [
        (230, None),
        (230, 1024),
        (320, None),
        (320, 1024),
        (None, None),
        (None, 1024),
    ]
    pre_230_base = _simulate_offloading_case(s_pre.cases[0])
    pre_230_off = _simulate_offloading_case(s_pre.cases[1])
    pre_320_base = _simulate_offloading_case(s_pre.cases[2])
    pre_320_off = _simulate_offloading_case(s_pre.cases[3])
    pre_big_base = _simulate_offloading_case(s_pre.cases[4])
    pre_big_off = _simulate_offloading_case(s_pre.cases[5])
    assert pre_230_base["preemptions"] >= 1 and pre_230_off["preemptions"] >= 1
    assert pre_230_off["recomputed"] < pre_230_base["recomputed"]
    assert pre_230_off["loaded_blocks"] > 0
    assert pre_320_base["preemptions"] >= 1 and pre_320_off["preemptions"] >= 1
    assert pre_320_off["recomputed"] < pre_320_base["recomputed"]
    assert pre_320_off["loaded_blocks"] > 0
    assert pre_big_base["preemptions"] == 0 and pre_big_off["preemptions"] == 0
    assert pre_big_off["loaded_blocks"] == 0

    # 4. kv-offloading-cpu-capacity-lru-sweep：阶梯式复用距离扫描产生单调命中曲线
    s_lru = get_benchmark_suite("scheduler", "kv-offloading-cpu-capacity-lru-sweep")
    assert len(s_lru.cases) == 5
    assert s_lru.interleave == (CaseDimension.KV_OFFLOAD_CPU_BLOCKS,)
    assert [c.key.kv_offload_cpu_blocks for c in s_lru.cases] == [
        None,
        64,
        160,
        224,
        384,
    ]
    lru_sims = [_simulate_offloading_case(c) for c in s_lru.cases]
    assert [sum(sim["l2_hits"]) for sim in lru_sims] == [0, 0, 1024, 2048, 4096]
    assert lru_sims[1]["evicted_cpu_blocks"] > lru_sims[2]["evicted_cpu_blocks"] > 0
    assert lru_sims[2]["evicted_cpu_blocks"] > lru_sims[3]["evicted_cpu_blocks"] > 0
    assert lru_sims[4]["evicted_cpu_blocks"] == 0

    # 确认 4 套均默认启用 full-and-piecewise CUDA Graph 且能生成完整的奇偶交替执行计划
    for suite in (s_hit, s_async, s_pre, s_lru):
        assert all(
            c.key.cudagraph_mode is CudaGraphMode.FULL_AND_PIECEWISE for c in suite.cases
        )
        plan = build_scheduler_run_plan(
            suite.cases,
            warmup=suite.warmup,
            repeats=suite.repeats,
            interleave=suite.interleave,
        )
        assert len(plan) == len(suite.cases) * (suite.warmup + suite.repeats)
