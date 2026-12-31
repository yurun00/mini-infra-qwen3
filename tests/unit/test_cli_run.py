"""`mini-infra run` 参数归一化、调度路径选择与调度器指标输出的 CPU 单元测试。"""

import argparse
from dataclasses import replace

import pytest

from mini_infra.cli.commands.run import (
    add_run_args,
    build_engine_config,
    print_result,
    resolve_budgets,
    resolve_compare_feature,
    run_config,
    shrink_budgets,
    uses_scheduler,
)
from mini_infra.config import (
    BatchingMethod,
    ChunkedPrefillConfig,
    CudaGraphMode,
    DenseCacheConfig,
    EngineConfig,
    KVOffloadingConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    SpeculativeConfig,
    TokenBudgetConfig,
)
from mini_infra.engine import (
    GenerationResult,
    ScheduleResult,
)
from mini_infra.engine.legacy import LockstepResult
from mini_infra.entrypoints import GenerationOptions
from mini_infra.profiling import ProfilerConfig

KV = DenseCacheConfig()
SEQS = [[3, 5, 7, 9], [11, 13], [2, 4, 6], [8, 10, 12, 14, 16]]


class FakeTokenizer:
    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(str(t) for t in token_ids)


def make_opts(**kwargs):
    return GenerationOptions(eos_token_id=-1, stop_on_eos=False, **kwargs)


def test_resolve_budgets():
    assert resolve_budgets([8], 4) == 8
    assert resolve_budgets([8, 24, 8, 24], 4) == [8, 24, 8, 24]
    with pytest.raises(ValueError, match="1 个值或与 prompts 数量一致"):
        resolve_budgets([8, 24], 4)
    with pytest.raises(ValueError, match="必须大于 0"):
        resolve_budgets([0], 4)
    assert shrink_budgets(32, 2) == 2
    assert shrink_budgets([1, 8, 24], 2) == [1, 2, 2]


def test_run_args_parse_per_request_budgets_and_max_running():
    parser = add_run_args(argparse.ArgumentParser())
    args = parser.parse_args(
        [
            "--max-new-tokens",
            "8",
            "24",
            "8",
            "24",
            "--max-running-requests",
            "2",
        ]
    )
    assert args.max_new_tokens == [8, 24, 8, 24]
    assert args.max_running_requests == 2
    defaults = parser.parse_args([])
    assert defaults.max_new_tokens == [32]
    assert defaults.max_running_requests is None
    assert defaults.batching_policy == "prefill-first"
    assert defaults.token_budget is None


def test_run_args_parse_batching_policy_and_token_budget():
    parser = add_run_args(argparse.ArgumentParser())
    args = parser.parse_args(
        ["--batching-policy", "token-budget", "--token-budget", "256"]
    )
    assert args.batching_policy == "token-budget"
    assert args.token_budget == 256
    with pytest.raises(SystemExit):
        parser.parse_args(["--batching-policy", "budgeted"])


def test_run_args_build_chunked_prefill_engine_config():
    parser = add_run_args(argparse.ArgumentParser())
    args = parser.parse_args(
        [
            "--caching-method",
            "paged-kv-cache",
            "--batching-method",
            "continuous-batching",
            "--batching-policy",
            "chunked-prefill",
            "--token-budget",
            "128",
            "--max-running-requests",
            "4",
        ]
    )
    config = build_engine_config(args)
    assert config.scheduler_config.batching_policy == ChunkedPrefillConfig(128)
    assert config.scheduler_config.max_running_requests == 4


def test_run_config_token_budget_matches_prefill_first(diverse_model_config):
    cont = EngineConfig(
        KV,
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )
    budgets = [3, 2, 4, 1]
    opts = make_opts()
    prefill_first = run_config(
        cont, diverse_model_config, "cpu", SEQS, SEQS, budgets, opts, via_scheduler=True
    )
    budgeted = run_config(
        replace(
            cont,
            scheduler_config=replace(
                cont.scheduler_config, batching_policy=TokenBudgetConfig(4)
            ),
        ),
        diverse_model_config,
        "cpu",
        SEQS,
        SEQS,
        budgets,
        opts,
        via_scheduler=True,
    )
    assert [s.token_ids for s in budgeted.sequences] == [
        s.token_ids for s in prefill_first.sequences
    ]

    with pytest.raises(ValueError, match="仅支持 continuous-batching"):
        EngineConfig(
            KV,
            batching_method=BatchingMethod.FIXED,
            scheduler_config=SchedulerConfig(batching_policy=TokenBudgetConfig(4)),
        )


def test_uses_scheduler_only_when_continuous_present():
    fixed = EngineConfig(KV, batching_method=BatchingMethod.FIXED)
    cont = EngineConfig(KV, batching_method=BatchingMethod.CONTINUOUS)
    assert uses_scheduler([fixed, cont])
    assert not uses_scheduler([fixed, EngineConfig(KV)])


def test_run_config_uses_scheduler_for_all_methods_when_via_scheduler(
    diverse_model_config,
):
    none_cfg = EngineConfig(
        KV,
        batching_method=BatchingMethod.NONE,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )
    fixed = EngineConfig(
        KV,
        batching_method=BatchingMethod.FIXED,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )
    cont = EngineConfig(
        KV,
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )
    budgets = [3, 2, 4, 1]
    opts = make_opts()

    none_sched = run_config(
        none_cfg,
        diverse_model_config,
        "cpu",
        SEQS,
        SEQS,
        budgets,
        opts,
        via_scheduler=True,
    )
    fixed_sched = run_config(
        fixed,
        diverse_model_config,
        "cpu",
        SEQS,
        SEQS,
        budgets,
        opts,
        via_scheduler=True,
    )
    cont_sched = run_config(
        cont,
        diverse_model_config,
        "cpu",
        SEQS,
        SEQS,
        budgets,
        opts,
        via_scheduler=True,
    )
    fixed_plain = run_config(
        fixed,
        diverse_model_config,
        "cpu",
        SEQS,
        SEQS,
        budgets,
        opts,
        via_scheduler=False,
    )

    assert isinstance(none_sched, ScheduleResult)
    assert none_sched.batching_method is BatchingMethod.NONE
    assert none_sched.schedule_metrics.max_running_requests == 1
    assert isinstance(fixed_sched, ScheduleResult)
    assert fixed_sched.batching_method is BatchingMethod.FIXED
    assert fixed_sched.schedule_metrics.max_running_requests == 2
    assert isinstance(cont_sched, ScheduleResult)
    assert isinstance(fixed_plain, GenerationResult)
    assert isinstance(fixed_plain, LockstepResult)
    assert not isinstance(fixed_plain, ScheduleResult)
    tokens = [s.token_ids for s in fixed_sched.sequences]
    assert tokens == [s.token_ids for s in cont_sched.sequences]
    assert tokens == [s.token_ids for s in none_sched.sequences]


def test_run_config_scheduler_supports_profile_and_rejects_all_steps_or_missing_kv(
    diverse_model_config,
):
    fixed = EngineConfig(KV, batching_method=BatchingMethod.FIXED)
    profiled = run_config(
        fixed,
        diverse_model_config,
        "cpu",
        SEQS,
        SEQS,
        2,
        make_opts(profiler_config=ProfilerConfig()),
        via_scheduler=True,
    )
    assert profiled.op_breakdown is not None
    assert profiled.op_breakdown.total_ms > 0

    with pytest.raises(ValueError, match="all-steps"):
        run_config(
            fixed,
            diverse_model_config,
            "cpu",
            SEQS,
            SEQS,
            2,
            make_opts(logits_capture="all-steps"),
            via_scheduler=True,
        )
    no_kv = EngineConfig(batching_method=BatchingMethod.FIXED)
    with pytest.raises(ValueError, match="KV Cache"):
        run_config(
            no_kv,
            diverse_model_config,
            "cpu",
            SEQS,
            SEQS,
            2,
            make_opts(),
            via_scheduler=True,
        )


def test_print_result_shows_schedule_metrics(diverse_model_config, capsys):
    cont = EngineConfig(
        KV,
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )
    res = run_config(
        cont, diverse_model_config, "cpu", SEQS, SEQS, [3, 2, 4, 1], make_opts(), True
    )
    print_result(cont, res, FakeTokenizer())
    out = capsys.readouterr().out
    for key in (
        "Makespan",
        "TTFT p50/p95",
        "ITL p50/p95/max",
        "Cache 管理耗时占比",
        "并发容量利用率",
        "峰值 KV Cache Pool",
    ):
        assert key in out


def test_run_config_and_print_result_dense_vs_paged(diverse_model_config, capsys):
    dense_cfg = EngineConfig(
        DenseCacheConfig(),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )
    paged_cfg = EngineConfig(
        PagedCacheConfig(block_size=4),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )
    assert uses_scheduler([dense_cfg, paged_cfg])

    budgets = [3, 2, 4, 1]
    opts = make_opts()
    dense_res = run_config(
        dense_cfg,
        diverse_model_config,
        "cpu",
        SEQS,
        SEQS,
        budgets,
        opts,
        via_scheduler=True,
    )
    paged_res = run_config(
        paged_cfg,
        diverse_model_config,
        "cpu",
        SEQS,
        SEQS,
        budgets,
        opts,
        via_scheduler=True,
    )

    assert [s.token_ids for s in dense_res.sequences] == [
        s.token_ids for s in paged_res.sequences
    ]
    print_result(paged_cfg, paged_res, FakeTokenizer())
    out = capsys.readouterr().out
    assert "峰值 KV Cache Pool" in out
    assert "Paged physical block pool: block_size=4" in out


def test_print_result_lockstep_has_no_schedule_metrics(diverse_model_config, capsys):
    fixed = EngineConfig(KV, batching_method=BatchingMethod.FIXED)
    res = run_config(
        fixed,
        diverse_model_config,
        "cpu",
        SEQS,
        SEQS,
        2,
        make_opts(),
        via_scheduler=False,
    )
    print_result(fixed, res, FakeTokenizer())
    out = capsys.readouterr().out
    assert "Cache 管理耗时占比" not in out


def test_compare_feature_prefix_caching_disabled_vs_enabled(diverse_model_config, capsys):
    """其余参数不变，仅切换 prefix caching，输出一致且命中共享前缀。"""
    args = parse_run_args(
        "--caching-method",
        "paged-kv-cache",
        "--kv-block-size",
        "4",
        "--batching-method",
        "continuous-batching",
        "--max-running-requests",
        "1",
        "--batching-policy",
        "chunked-prefill",
        "--token-budget",
        "8",
        "--compare-feature",
        "prefix-caching",
        "disabled",
        "enabled",
    )
    (disabled_cfg, enabled_cfg), name = resolve_compare_feature(args)
    assert name == "prefix-caching: disabled vs enabled"
    assert disabled_cfg.kv_cache_config == PagedCacheConfig(block_size=4)
    assert enabled_cfg.kv_cache_config == PagedCacheConfig(
        block_size=4, is_prefix_caching_enabled=True
    )

    shared_prefix = [3, 5, 7, 9, 11, 13, 15, 17, 19]
    sequences = [[*shared_prefix, 21, 23], [*shared_prefix, 25]]
    disabled = run_config(
        disabled_cfg,
        diverse_model_config,
        "cpu",
        sequences,
        sequences,
        3,
        make_opts(),
        via_scheduler=True,
    )
    enabled = run_config(
        enabled_cfg,
        diverse_model_config,
        "cpu",
        sequences,
        sequences,
        3,
        make_opts(),
        via_scheduler=True,
    )
    assert [s.token_ids for s in enabled.sequences] == [
        s.token_ids for s in disabled.sequences
    ]
    assert [s.initial_prefix_cache_hit_tokens for s in enabled.sequences] == [0, 8]

    print_result(enabled_cfg, enabled, FakeTokenizer())
    out = capsys.readouterr().out
    assert "请求 1 prefix cache 命中 Token 数: 8 / 10" in out
    assert "实际 Prefill 计算的 Prompt Token 数: 13 / 21" in out
    assert "Prefix cache: 命中 Token 8 / Prompt Token 21" in out


def test_prefix_caching_flag_requires_paged_kv_cache():
    with pytest.raises(ValueError, match="prefix caching 仅支持 paged-kv-cache"):
        build_engine_config(parse_run_args("--prefix-caching", "enabled"))


def parse_run_args(*argv: str) -> argparse.Namespace:
    return add_run_args(argparse.ArgumentParser()).parse_args(list(argv))


def test_build_engine_config_from_flat_args():
    assert build_engine_config(parse_run_args()) == EngineConfig(DenseCacheConfig())
    args = parse_run_args(
        "--caching-method",
        "paged-kv-cache",
        "--kv-block-size",
        "8",
        "--num-kv-blocks",
        "32",
        "--batching-method",
        "continuous-batching",
        "--max-running-requests",
        "4",
        "--batching-policy",
        "token-budget",
        "--token-budget",
        "64",
        "--cudagraph-mode",
        "full-decode",
    )
    assert build_engine_config(args) == EngineConfig(
        PagedCacheConfig(block_size=8, num_blocks=32),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=4, batching_policy=TokenBudgetConfig(64)
        ),
        cudagraph_mode=CudaGraphMode.FULL_DECODE,
    )


def test_resolve_compare_feature_overrides_one_arg_and_keeps_the_rest():
    base = (
        "--batching-method",
        "continuous-batching",
        "--kv-block-size",
        "8",
        "--token-budget",
        "64",
    )

    configs, name = resolve_compare_feature(
        parse_run_args(
            *base,
            "--compare-feature",
            "caching-method",
            "dense-kv-cache",
            "paged-kv-cache",
        )
    )
    assert name == "caching-method: dense-kv-cache vs paged-kv-cache"
    assert configs[0].kv_cache_config == DenseCacheConfig()
    assert configs[1].kv_cache_config == PagedCacheConfig(block_size=8)
    assert (
        configs[0].batching_method
        is configs[1].batching_method
        is BatchingMethod.CONTINUOUS
    )

    configs, _ = resolve_compare_feature(
        parse_run_args(
            *base,
            "--compare-feature",
            "batching-method",
            "fixed-batching",
            "continuous-batching",
        )
    )
    assert [c.batching_method for c in configs] == [
        BatchingMethod.FIXED,
        BatchingMethod.CONTINUOUS,
    ]

    # 嵌套字段：token-budget 的预算取自其余参数中的 --token-budget
    configs, _ = resolve_compare_feature(
        parse_run_args(
            *base,
            "--compare-feature",
            "batching-policy",
            "prefill-first",
            "token-budget",
        )
    )
    assert [c.scheduler_config for c in configs] == [
        SchedulerConfig(batching_policy=PrefillFirstConfig()),
        SchedulerConfig(batching_policy=TokenBudgetConfig(64)),
    ]

    # 嵌套字段的数值参数同样可直接对比
    configs, _ = resolve_compare_feature(
        parse_run_args(
            *base,
            "--batching-policy",
            "token-budget",
            "--compare-feature",
            "token-budget",
            "128",
            "256",
        )
    )
    assert [c.scheduler_config for c in configs] == [
        SchedulerConfig(batching_policy=TokenBudgetConfig(128)),
        SchedulerConfig(batching_policy=TokenBudgetConfig(256)),
    ]

    # 默认不限的整型参数接受 none
    configs, _ = resolve_compare_feature(
        parse_run_args(*base, "--compare-feature", "max-running-requests", "none", "2")
    )
    assert [c.scheduler_config.max_running_requests for c in configs] == [
        None,
        2,
    ]

    configs, name = resolve_compare_feature(
        parse_run_args(
            *base,
            "--caching-method",
            "paged-kv-cache",
            "--compare-feature",
            "cudagraph-mode",
            "none",
            "full-and-piecewise",
        )
    )
    assert name == "cudagraph-mode: none vs full-and-piecewise"
    assert [c.cudagraph_mode for c in configs] == [
        CudaGraphMode.NONE,
        CudaGraphMode.FULL_AND_PIECEWISE,
    ]


@pytest.mark.parametrize(
    "compare",
    [
        ("prompts", "a", "b"),  # 非 EngineConfig 参数
        ("caching-method", "dense-kv-cache", "dense-kv-cache"),  # 相同配置
        (
            "kv-block-size",
            "8",
            "16",
        ),  # dense-kv-cache 下 block size 不生效，合成相同配置
        ("caching-method", "dense-kv-cache", "invalid"),
        ("batching-method", "fixed", "continuous"),
        ("max-running-requests", "two", "4"),
        ("caching-method", "none", "dense-kv-cache", "extra"),  # 必须恰好 3 个
        (
            "batching-policy",
            "prefill-first",
            "token-budget",
        ),  # 未提供 --token-budget
        ("cudagraph-mode", "none", "unknown"),
    ],
)
def test_resolve_compare_feature_rejects_invalid(compare):
    with pytest.raises((ValueError, SystemExit)):
        resolve_compare_feature(parse_run_args("--compare-feature", *compare))


def test_run_args_speculative_flags_compare_feature_and_print_result(
    diverse_model_config, capsys
):
    """验证 --draft-model / --draft-revision / --dtype / --no-stop-on-eos /
    --num-speculative-tokens、--compare-feature 对比与 SpeculativeMetrics 打印。"""
    defaults = parse_run_args()
    assert defaults.revision is None
    assert defaults.draft_model is None
    assert defaults.draft_revision is None
    assert defaults.dtype is None
    assert defaults.stop_on_eos is True
    assert defaults.num_speculative_tokens is None

    args = parse_run_args(
        "--caching-method",
        "paged-kv-cache",
        "--kv-block-size",
        "4",
        "--batching-method",
        "continuous-batching",
        "--batching-policy",
        "ragged-batch",
        "--token-budget",
        "16",
        "--draft-model",
        "Qwen/Qwen3-0.6B",
        "--draft-revision",
        "rev-draft",
        "--dtype",
        "float16",
        "--no-stop-on-eos",
        "--num-speculative-tokens",
        "4",
    )
    assert args.draft_model == "Qwen/Qwen3-0.6B"
    assert args.draft_revision == "rev-draft"
    assert args.dtype == "float16"
    assert args.stop_on_eos is False
    cfg = build_engine_config(args)
    assert cfg.speculative_config == SpeculativeConfig(
        4, model="Qwen/Qwen3-0.6B", revision="rev-draft"
    )
    assert cfg.scheduler_config.batching_policy == RaggedBatchConfig(16)

    # --compare-feature draft-model A B 支持跨草稿模型对比
    draft_cmp_args = parse_run_args(
        "--caching-method",
        "paged-kv-cache",
        "--kv-block-size",
        "4",
        "--batching-method",
        "continuous-batching",
        "--batching-policy",
        "ragged-batch",
        "--token-budget",
        "16",
        "--num-speculative-tokens",
        "4",
        "--compare-feature",
        "draft-model",
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-1.7B",
    )
    (draft_cfg1, draft_cfg2), draft_label = resolve_compare_feature(draft_cmp_args)
    assert draft_label == "draft-model: Qwen/Qwen3-0.6B vs Qwen/Qwen3-1.7B"
    assert draft_cfg1.speculative_config == SpeculativeConfig(4, model="Qwen/Qwen3-0.6B")
    assert draft_cfg2.speculative_config == SpeculativeConfig(4, model="Qwen/Qwen3-1.7B")

    # --compare-feature num-speculative-tokens none 4 配合 --draft-model 自动生效
    cmp_args = parse_run_args(
        "--caching-method",
        "paged-kv-cache",
        "--kv-block-size",
        "4",
        "--batching-method",
        "continuous-batching",
        "--batching-policy",
        "ragged-batch",
        "--token-budget",
        "16",
        "--draft-model",
        diverse_model_config.model,
        "--compare-feature",
        "num-speculative-tokens",
        "none",
        "4",
    )
    (base_cfg, spec_cfg), label = resolve_compare_feature(cmp_args)
    assert label == "num-speculative-tokens: none vs 4"
    assert base_cfg.speculative_config is None
    assert spec_cfg.speculative_config == SpeculativeConfig(
        4, model=diverse_model_config.model
    )

    with pytest.raises(ValueError, match="必须同时指定 --draft-model"):
        build_engine_config(parse_run_args("--num-speculative-tokens", "4"))
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        build_engine_config(
            parse_run_args(
                "--num-speculative-tokens", "0", "--draft-model", "Qwen/Qwen3-0.6B"
            )
        )

    base_res = run_config(
        base_cfg,
        diverse_model_config,
        "cpu",
        SEQS,
        SEQS,
        [4, 3, 5, 2],
        make_opts(),
        True,
    )
    spec_res = run_config(
        spec_cfg,
        diverse_model_config,
        "cpu",
        SEQS,
        SEQS,
        [4, 3, 5, 2],
        make_opts(),
        True,
    )
    assert [s.token_ids for s in spec_res.sequences] == [
        s.token_ids for s in base_res.sequences
    ]
    print_result(spec_cfg, spec_res, FakeTokenizer())
    out = capsys.readouterr().out
    for key in (
        "Speculative Decoding:",
        "Speculative 接受长度:",
        "Speculative 逐位接受率:",
        "Speculative Draft 统计:",
    ):
        assert key in out


def _setup_cli_run_cpu_env(tmp_path, monkeypatch):
    """构造临时 tiny Target/Draft 目录并将 _handle_run 重定向至 CPU 的测试辅助。"""
    import dataclasses
    import json

    import torch
    from safetensors.torch import save_file

    import mini_infra.cli.commands.run as cli_run_mod
    from mini_infra.model import Qwen3Config, Qwen3ForCausalLM

    def _write_dir(name: str, num_layers: int, seed: int):
        model_dir = tmp_path / name
        model_dir.mkdir()
        torch.manual_seed(seed)
        cfg = Qwen3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=num_layers,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            torch_dtype="float32",
            tie_word_embeddings=True,
        )
        model = Qwen3ForCausalLM(cfg).eval()
        (model_dir / "config.json").write_text(
            json.dumps(dataclasses.asdict(cfg)), encoding="utf-8"
        )
        save_file(
            {
                k: v.detach().cpu().contiguous()
                for k, v in model.state_dict().items()
                if k != "lm_head.weight"
            },
            str(model_dir / "model.safetensors"),
        )
        return model_dir

    class _StubTokenizer:
        eos_token_id = 63

        def __init__(self, _model_dir: str) -> None:
            pass

        def encode_chat_prompt(self, prompt: str) -> list[int]:
            return [1, 2, 3, 4, (len(prompt) % 20) + 5]

        def decode(self, token_ids, skip_special_tokens=True) -> str:
            return " ".join(str(t) for t in token_ids)

    real_device = torch.device

    def _cpu_device(spec):
        return real_device("cpu") if spec == "cuda" else real_device(spec)

    monkeypatch.setattr(cli_run_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cli_run_mod.torch, "device", _cpu_device)
    monkeypatch.setattr(cli_run_mod, "Qwen3Tokenizer", _StubTokenizer)

    target_dir = _write_dir("tiny_target", num_layers=2, seed=7)
    draft_dir = _write_dir("tiny_draft", num_layers=1, seed=19)
    return cli_run_mod, target_dir, draft_dir


def test_handle_run_single_paged_config_uses_worker_loading_and_resident_engine(
    tmp_path, monkeypatch, capsys
):
    """单配置 Paged CLI 路径不直接加载模型，单常驻 EngineCore 复用 warmup 与实测。"""
    import mini_infra.worker.resource_pool as resource_pool_mod
    from mini_infra.engine import EngineCore

    cli_run_mod, model_dir, _ = _setup_cli_run_cpu_env(tmp_path, monkeypatch)
    assert not hasattr(cli_run_mod, "load_model")

    load_calls = 0
    orig_load = resource_pool_mod.load_model

    def _counted_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return orig_load(*args, **kwargs)

    engine_init_count = 0
    orig_init_runtime = EngineCore._init_runtime

    def _counted_init_runtime(self, *args, **kwargs):
        nonlocal engine_init_count
        engine_init_count += 1
        return orig_init_runtime(self, *args, **kwargs)

    monkeypatch.setattr(resource_pool_mod, "load_model", _counted_load)
    monkeypatch.setattr(EngineCore, "_init_runtime", _counted_init_runtime)

    args = parse_run_args(
        "--model",
        str(model_dir),
        "--dtype",
        "float32",
        "--caching-method",
        "paged-kv-cache",
        "--kv-block-size",
        "4",
        "--batching-method",
        "continuous-batching",
        "--batching-policy",
        "ragged-batch",
        "--token-budget",
        "16",
        "--num-speculative-tokens",
        "2",
        "--draft-model",
        str(model_dir),
        "--warmup",
        "2",
        "--max-new-tokens",
        "4",
        "--no-stop-on-eos",
        "--profile",
    )
    exit_code = cli_run_mod._handle_run(args)
    assert exit_code == 0
    assert engine_init_count == 1
    assert load_calls == 1
    stdout = capsys.readouterr().out
    assert "Speculative Decoding:" in stdout
    assert "算子与模块耗时分析 (Profiler)" in stdout


def test_handle_run_compare_feature_shares_worker_resource_pool(
    tmp_path, monkeypatch, capsys
):
    """--compare-feature 双 Paged 与 Dense vs Paged 统一经 WorkerResourcePool 复用权重
    （各常驻 EngineCore 独占自身 KV 池）。"""
    import mini_infra.worker.resource_pool as resource_pool_mod
    from mini_infra.engine import EngineCore
    from mini_infra.worker import PagedBlockCache

    cli_run_mod, target_dir, draft_dir = _setup_cli_run_cpu_env(tmp_path, monkeypatch)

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

    engine_init_count = 0
    orig_init_runtime = EngineCore._init_runtime

    def _counted_init_runtime(self, *args, **kwargs):
        nonlocal engine_init_count
        engine_init_count += 1
        return orig_init_runtime(self, *args, **kwargs)

    monkeypatch.setattr(resource_pool_mod, "load_model", _counted_load)
    monkeypatch.setattr(PagedBlockCache, "__init__", _counted_kv_init)
    monkeypatch.setattr(EngineCore, "_init_runtime", _counted_init_runtime)

    # 1. 双 Paged 对比（none vs speculative k=3）：两个常驻 EngineCore 复用 Target 权重并
    #    各自独占 KV 池
    args = parse_run_args(
        "--model",
        str(target_dir),
        "--dtype",
        "float32",
        "--caching-method",
        "paged-kv-cache",
        "--kv-block-size",
        "4",
        "--batching-method",
        "continuous-batching",
        "--batching-policy",
        "ragged-batch",
        "--token-budget",
        "16",
        "--draft-model",
        str(draft_dir),
        "--compare-feature",
        "num-speculative-tokens",
        "none",
        "3",
        "--warmup",
        "1",
        "--max-new-tokens",
        "4",
        "--no-stop-on-eos",
    )
    assert cli_run_mod._handle_run(args) == 0
    assert engine_init_count == 2
    assert load_calls == 2  # Target 1 次 + Draft 1 次（绝不重复加载 Target）
    assert kv_cache_calls == 3  # 引擎 1 Target 池 + 引擎 2 Target 池 + 引擎 2 Draft 池
    stdout = capsys.readouterr().out
    assert "逐请求 Token 一致: True" in stdout
    assert "Speculative 接受率:" in stdout

    # 2. 混合对比（dense vs paged）：Dense 路径同样复用同一份 Target 权重
    load_calls = 0
    kv_cache_calls = 0
    engine_init_count = 0
    mixed_args = parse_run_args(
        "--model",
        str(target_dir),
        "--dtype",
        "float32",
        "--batching-method",
        "continuous-batching",
        "--compare-feature",
        "caching-method",
        "dense-kv-cache",
        "paged-kv-cache",
        "--kv-block-size",
        "4",
        "--warmup",
        "1",
        "--max-new-tokens",
        "3",
        "--no-stop-on-eos",
    )
    assert cli_run_mod._handle_run(mixed_args) == 0
    assert engine_init_count == 1
    assert load_calls == 1
    assert kv_cache_calls == 1
    mixed_stdout = capsys.readouterr().out
    assert "逐请求 Token 一致: True" in mixed_stdout


def test_run_args_kv_offloading_flags_compare_feature_and_print_result(
    diverse_model_config, tmp_path, monkeypatch, capsys
):
    """验证 --kv-offload-cpu-blocks / --kv-offload-sync-load-max-blocks 参数解析、
    --compare-feature 对比、非法组合校验与 OffloadingMetrics 打印。"""
    defaults = parse_run_args()
    assert defaults.kv_offload_cpu_blocks is None
    assert defaults.kv_offload_sync_load_max_blocks == 0

    args = parse_run_args(
        "--caching-method",
        "paged-kv-cache",
        "--kv-block-size",
        "4",
        "--num-kv-blocks",
        "7",
        "--prefix-caching",
        "enabled",
        "--batching-method",
        "continuous-batching",
        "--max-running-requests",
        "1",
        "--batching-policy",
        "ragged-batch",
        "--token-budget",
        "32",
        "--kv-offload-cpu-blocks",
        "16",
        "--kv-offload-sync-load-max-blocks",
        "2",
    )
    cfg = build_engine_config(args)
    assert cfg.kv_offloading_config == KVOffloadingConfig(
        num_cpu_blocks=16, sync_load_max_blocks=2
    )

    # --compare-feature kv-offload-cpu-blocks none 16 自动合成无卸载 vs 卸载对照
    cmp_args = parse_run_args(
        "--caching-method",
        "paged-kv-cache",
        "--kv-block-size",
        "4",
        "--num-kv-blocks",
        "7",
        "--prefix-caching",
        "enabled",
        "--batching-method",
        "continuous-batching",
        "--max-running-requests",
        "1",
        "--batching-policy",
        "ragged-batch",
        "--token-budget",
        "32",
        "--compare-feature",
        "kv-offload-cpu-blocks",
        "none",
        "16",
    )
    (base_cfg, offload_cfg), label = resolve_compare_feature(cmp_args)
    assert label == "kv-offload-cpu-blocks: none vs 16"
    assert base_cfg.kv_offloading_config is None
    assert offload_cfg.kv_offloading_config == KVOffloadingConfig(num_cpu_blocks=16)

    # 未启用 prefix caching 时立即被 EngineConfig 拒绝
    with pytest.raises(ValueError, match="prefix caching"):
        build_engine_config(
            parse_run_args(
                "--caching-method",
                "paged-kv-cache",
                "--batching-method",
                "continuous-batching",
                "--batching-policy",
                "ragged-batch",
                "--token-budget",
                "16",
                "--kv-offload-cpu-blocks",
                "8",
            )
        )

    # 未启用 --kv-offload-cpu-blocks 但指定非零 sync-load-max-blocks 时在 _handle_run 报错
    cli_run_mod, target_dir, _ = _setup_cli_run_cpu_env(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="--kv-offload-cpu-blocks"):
        cli_run_mod._handle_run(
            parse_run_args(
                "--model",
                str(target_dir),
                "--kv-offload-sync-load-max-blocks",
                "2",
            )
        )

    # 端到端运行并检查 OffloadingMetrics 打印
    shared_prefix = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    seqs = [
        [*shared_prefix, 18, 19],
        [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 14, 15, 16, 17],
        [*shared_prefix, 22, 24],
    ]
    base_res = run_config(
        base_cfg, diverse_model_config, "cpu", seqs, seqs, 3, make_opts(), True
    )
    offload_res = run_config(
        offload_cfg, diverse_model_config, "cpu", seqs, seqs, 3, make_opts(), True
    )
    assert [s.token_ids for s in offload_res.sequences] == [
        s.token_ids for s in base_res.sequences
    ]
    print_result(offload_cfg, offload_res, FakeTokenizer())
    out = capsys.readouterr().out
    for key in (
        "L2 offload 命中 Token 数:",
        "KV Offloading cpu offload pool:",
        "KV Offloading L2 命中:",
        "KV Offloading 作业与重叠:",
        "KV Offloading 传输性能:",
        "submit=",
        "KV Offloading 等待与隐藏:",
    ):
        assert key in out

    # --compare-feature kv-offload-cpu-blocks 经 _handle_run 端到端打通
    cmp_run_args = parse_run_args(
        "--model",
        str(target_dir),
        "--dtype",
        "float32",
        "--caching-method",
        "paged-kv-cache",
        "--kv-block-size",
        "4",
        "--prefix-caching",
        "enabled",
        "--batching-method",
        "continuous-batching",
        "--batching-policy",
        "ragged-batch",
        "--token-budget",
        "16",
        "--compare-feature",
        "kv-offload-cpu-blocks",
        "none",
        "8",
        "--warmup",
        "1",
        "--max-new-tokens",
        "3",
        "--no-stop-on-eos",
    )
    assert cli_run_mod._handle_run(cmp_run_args) == 0
    cmp_out = capsys.readouterr().out
    assert "逐请求 Token 一致: True" in cmp_out
    assert "KV Offloading L2 命中率:" in cmp_out
