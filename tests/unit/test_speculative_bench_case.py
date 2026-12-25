"""Stage 3 单元测试：Speculative 单用例基准、正确性门禁与 CLI 贯通（CPU 可运行）。"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pydantic
import pytest
import torch

from mini_infra.bench import correctness as correctness_mod
from mini_infra.bench.cases import (
    BenchmarkCase,
    SyntheticPrompts,
    WorkloadProfile,
)
from mini_infra.bench.context import BenchmarkExecutionContext
from mini_infra.bench.efficiency import HardwarePeakSpecs, ModelCostProfile
from mini_infra.bench.result import (
    build_benchmark_record,
    load_benchmark_record,
    save_benchmark_record,
    validate_benchmark_record,
)
from mini_infra.bench.scheduler import run_case
from mini_infra.cli import build_parser
from mini_infra.cli.commands.bench import scheduler as sched_cmd
from mini_infra.core import (
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    SequenceOutput,
    SpeculativeConfig,
)
from mini_infra.engine import BatchingMethod, EngineConfig
from mini_infra.model import (
    DEFAULT_MODEL_ID,
    MODEL_REVISIONS,
    ModelConfig,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from mini_infra.verification.smoke import save_model_dir
from mini_infra.worker import open_resource_pool


def _make_dummy_arch(vocab_size: int = 128) -> Qwen3Config:
    return Qwen3Config(
        vocab_size=vocab_size,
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


def _spec_engine_config(
    draft_model: str,
    *,
    num_spec_tokens: int = 3,
    draft_revision: str | None = None,
    block_size: int = 4,
    token_budget: int = 64,
    max_running_requests: int | None = 2,
) -> EngineConfig:
    return EngineConfig(
        PagedCacheConfig(block_size=block_size),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=max_running_requests,
            batching_policy=RaggedBatchConfig(token_budget=token_budget),
        ),
        speculative_config=SpeculativeConfig(
            num_spec_tokens,
            model=draft_model,
            revision=draft_revision,
        ),
    )


def test_check_correctness_multi_model_and_dtype_golden(tmp_path, monkeypatch):
    import json

    from mini_infra.core import SequenceOutput

    golden_path = tmp_path / "golden.json"
    golden_path.write_text(
        json.dumps(
            {
                "prompt": "p",
                "max_output_tokens": 3,
                "entries": {
                    DEFAULT_MODEL_ID: {"bfloat16": {"tokens": [1, 2, 3], "commit": "old"}}
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(correctness_mod, "GOLDEN_OUTPUT_PATH", golden_path)

    arch = _make_dummy_arch()
    other_model_cfg = ModelConfig("Qwen/Qwen3-4B", arch_config=arch, dtype="float16")
    fp16_override_cfg = ModelConfig(DEFAULT_MODEL_ID, arch_config=arch, dtype="float16")
    fake_tokenizer = SimpleNamespace(encode_chat_prompt=lambda _p: [1, 2, 3])

    def _forbid_generate(*_args, **_kwargs):
        raise AssertionError("缺失 (model, dtype) golden 时不应触发 generate")

    monkeypatch.setattr(correctness_mod, "generate", _forbid_generate)

    # 未登记的 (model, dtype) 跳过校验且不调用 generate
    for cfg in (other_model_cfg, fp16_override_cfg):
        report = correctness_mod.check_correctness(
            cfg,
            fake_tokenizer,
            EngineConfig(),
            torch.device("cpu"),
        )
        assert report.checked is False
        assert report.passed is None
        assert report.match_ratio is None

    # --update-golden 可为任意 (model, dtype) 写入新条目并保留既有条目
    def _fake_generate(*_args, **_kwargs):
        return SimpleNamespace(
            sequences=[SequenceOutput(0, [7, 8, 9], 3, 3, "max_tokens")],
            padded_output_tokens=lambda _idx: torch.tensor([7, 8, 9]),
            first_token_logits=None,
        )

    monkeypatch.setattr(correctness_mod, "generate", _fake_generate)
    updated = correctness_mod.check_correctness(
        other_model_cfg,
        fake_tokenizer,
        EngineConfig(),
        torch.device("cpu"),
        update_golden=True,
    )
    assert updated.checked is True
    assert updated.passed is True
    assert updated.updated_golden is True

    saved = json.loads(golden_path.read_text(encoding="utf-8"))
    assert saved["entries"][DEFAULT_MODEL_ID]["bfloat16"]["tokens"] == [1, 2, 3]
    assert saved["entries"]["Qwen/Qwen3-4B"]["float16"]["tokens"] == [7, 8, 9]

    # 写入后立即命中并通过校验
    checked = correctness_mod.check_correctness(
        other_model_cfg,
        fake_tokenizer,
        EngineConfig(),
        torch.device("cpu"),
    )
    assert checked.checked is True
    assert checked.passed is True
    assert checked.match_ratio == pytest.approx(1.0)


def test_check_correctness_update_golden_rejects_speculative():
    arch = _make_dummy_arch()
    cfg = ModelConfig(DEFAULT_MODEL_ID, arch_config=arch, dtype="bfloat16")
    fake_tokenizer = SimpleNamespace(encode_chat_prompt=lambda _p: [1, 2, 3])
    spec_cfg = _spec_engine_config(DEFAULT_MODEL_ID)

    with pytest.raises(ValueError, match="speculative decoding"):
        correctness_mod.check_correctness(
            cfg, fake_tokenizer, spec_cfg, torch.device("cpu"), update_golden=True
        )


def test_check_correctness_speculative_self_parity_cpu_real(
    diverse_model_config, small_draft_model_config
):
    fake_tokenizer = SimpleNamespace(encode_chat_prompt=lambda _p: [2, 5, 9, 13, 21])
    spec_cfg = _spec_engine_config(
        small_draft_model_config.model,
        num_spec_tokens=3,
        max_running_requests=2,
    )
    with open_resource_pool():
        report = correctness_mod.check_correctness(
            diverse_model_config,
            fake_tokenizer,
            spec_cfg,
            torch.device("cpu"),
        )
    assert report.checked is True
    assert report.passed is True
    assert report.match_ratio == pytest.approx(1.0)
    assert report.updated_golden is False


def test_check_correctness_speculative_low_precision_and_fp32_gates(monkeypatch):
    arch = _make_dummy_arch()
    bf16_cfg = ModelConfig("Qwen/Qwen3-4B", arch_config=arch, dtype="bfloat16")
    fp32_cfg = ModelConfig("Qwen/Qwen3-4B", arch_config=arch, dtype="float32")
    fake_tokenizer = SimpleNamespace(encode_chat_prompt=lambda _p: [1, 2, 3])
    spec_cfg = _spec_engine_config("Qwen/Qwen3-0.6B", num_spec_tokens=4)

    tokens_by_mode = {"target": [10, 20, 30], "spec": [10, 20, 99]}
    logits_by_mode = {
        "target": torch.tensor([1.0, 5.0, 2.0]),
        "spec": torch.tensor([1.1, 4.9, 2.05]),
    }

    def fake_generate(
        config,
        _model_config,
        _device,
        _prompts,
        _max_new_tokens,
        options=None,
    ):
        mode = "spec" if config.speculative_config is not None else "target"
        should_capture = bool(options is not None and options.logits_capture != "none")
        toks = tokens_by_mode[mode]
        return SimpleNamespace(
            sequences=[SequenceOutput(0, toks, 3, len(toks), "max_tokens")],
            padded_output_tokens=lambda _idx, t=toks: torch.tensor(t),
            first_token_logits=(logits_by_mode[mode],) if should_capture else None,
        )

    monkeypatch.setattr(correctness_mod, "generate", fake_generate)

    # bfloat16 下首 Token 一致且首步 Logits 误差在阈值内时通过
    rep_bf16_ok = correctness_mod.check_correctness(
        bf16_cfg, fake_tokenizer, spec_cfg, torch.device("cpu")
    )
    assert rep_bf16_ok.checked is True
    assert rep_bf16_ok.passed is True
    assert rep_bf16_ok.match_ratio == pytest.approx(2 / 3)

    # float32 下严格要求全序列一致
    rep_fp32_fail = correctness_mod.check_correctness(
        fp32_cfg, fake_tokenizer, spec_cfg, torch.device("cpu")
    )
    assert rep_fp32_fail.checked is True
    assert rep_fp32_fail.passed is False

    # bfloat16 下首步 Logits 误差超阈值则失败
    logits_by_mode["spec"] = torch.tensor([1.0, 8.0, 2.0])
    rep_bf16_bad_logits = correctness_mod.check_correctness(
        bf16_cfg, fake_tokenizer, spec_cfg, torch.device("cpu")
    )
    assert rep_bf16_bad_logits.passed is False

    # bfloat16 下首 Token 不一致即便 Logits 误差很小也失败
    logits_by_mode["spec"] = torch.tensor([1.0, 5.0, 2.0])
    tokens_by_mode["spec"] = [11, 20, 30]
    rep_bf16_bad_first = correctness_mod.check_correctness(
        bf16_cfg, fake_tokenizer, spec_cfg, torch.device("cpu")
    )
    assert rep_bf16_bad_first.passed is False


def test_run_case_speculative_cpu_end_to_end(
    diverse_model_config, small_draft_model_config
):
    profile = WorkloadProfile(
        workload_id="spec_test",
        prompt_source=SyntheticPrompts(prompt_lens=(6, 8)),
        output_budgets=(6, 6),
        arrival_ms=(0.0, 0.0),
    )
    spec_case = BenchmarkCase(
        workload_profile=profile,
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=4),
        scheduler_config=SchedulerConfig(
            max_running_requests=2,
            batching_policy=RaggedBatchConfig(token_budget=64),
        ),
        speculative_config=SpeculativeConfig(
            3,
            model=small_draft_model_config.model,
        ),
        suite_name="custom",
        engine="scheduler",
    )
    with open_resource_pool():
        result = run_case(
            model_config=diverse_model_config,
            device=torch.device("cpu"),
            case=spec_case,
            warmup=0,
            repeats=1,
        )

    assert result.key.num_speculative_tokens == 3
    assert result.key.draft_model == small_draft_model_config.model
    assert result.speculative_metrics is not None
    assert result.speculative_metrics.num_proposed_tokens.median > 0
    assert result.speculative_metrics.draft_kv_cache_pool_bytes > 0


def test_build_benchmark_record_writes_optional_speculative_config(
    diverse_model_config, small_draft_model_config
):
    profile = WorkloadProfile(
        workload_id="spec_io",
        prompt_source=SyntheticPrompts(prompt_lens=(4,)),
        output_budgets=(4,),
        arrival_ms=(0.0,),
    )
    spec_case = BenchmarkCase(
        workload_profile=profile,
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=4),
        scheduler_config=SchedulerConfig(
            max_running_requests=1,
            batching_policy=RaggedBatchConfig(token_budget=32),
        ),
        speculative_config=SpeculativeConfig(
            2, model=small_draft_model_config.model, revision="rev-d"
        ),
        suite_name="custom",
        engine="scheduler",
    )
    with open_resource_pool() as pool:
        target_model = pool.acquire_model(diverse_model_config, torch.device("cpu"))
        target_cost = ModelCostProfile.from_model(target_model)
        case_res = run_case(
            model_config=diverse_model_config,
            device=torch.device("cpu"),
            case=spec_case,
            warmup=0,
            repeats=1,
        )

    args = SimpleNamespace(
        tag="spec-io",
        profiling_mode=None,
    )
    hf_model_config = replace(diverse_model_config, model="Qwen/Qwen3-4B", revision=None)
    rec = build_benchmark_record(
        args=args,
        model_config=hf_model_config,
        engine_config_label=str(spec_case.engine_config),
        cases=[case_res],
        correctness=correctness_mod.CorrectnessReport(
            checked=True, passed=True, match_ratio=1.0
        ),
        env={"gpu": "CPU", "torch": torch.__version__},
        peaks=HardwarePeakSpecs(bandwidth_gbs=None, tflops=None),
        cost=target_cost,
        git={"commit": "abc1234", "branch": "main", "dirty": False, "message": ""},
        warmup=0,
        repeats=1,
        engine="scheduler",
    )
    # 顶层 model 与 config 统一由 ModelConfig 派生，不依赖 args 反射
    assert rec.model is not None
    assert rec.model.model == "Qwen/Qwen3-4B"
    assert rec.model.revision == MODEL_REVISIONS["Qwen/Qwen3-4B"]
    assert rec.model.dtype == str(hf_model_config.torch_dtype)
    assert rec.model.vocab_size == hf_model_config.arch_config.vocab_size
    assert rec.model.num_hidden_layers == hf_model_config.arch_config.num_hidden_layers
    assert rec.model.hidden_size == hf_model_config.arch_config.hidden_size
    assert rec.model.head_dim == hf_model_config.arch_config.head_dim
    assert rec.config["model"] == "Qwen/Qwen3-4B"
    assert rec.config["revision"] == MODEL_REVISIONS["Qwen/Qwen3-4B"]
    assert "draft_model" not in rec.config
    assert "draft_revision" not in rec.config
    assert "draft_parameter_bytes" not in rec.config
    assert "target_parameter_bytes" not in rec.config
    assert "cuda_memory_after_load" not in rec.config
    assert rec.model_cost is not None
    assert rec.model_cost["weight_bytes"] == target_cost.weight_bytes
    # 顶层 model 为强必填字段，缺失时 Schema 严格拒绝
    missing_model_payload = rec.model_dump(mode="json", exclude_none=True)
    missing_model_payload.pop("model")
    with pytest.raises(pydantic.ValidationError):
        validate_benchmark_record(missing_model_payload)
    # Case 级完整保留结构化 speculative_config（显式 revision 原样落盘）
    assert rec.cases[0].speculative_config is not None
    assert rec.cases[0].speculative_config.num_speculative_tokens == 2
    assert rec.cases[0].speculative_config.draft_model == small_draft_model_config.model
    assert rec.cases[0].speculative_config.draft_revision == "rev-d"

    # 本地路径未显式指定 revision 时为 None；内置 HF draft model 自动展开 MODEL_REVISIONS
    local_no_rev_res = replace(case_res, key=replace(case_res.key, draft_revision=None))
    hf_case_res = replace(
        case_res,
        key=replace(case_res.key, draft_model="Qwen/Qwen3-0.6B", draft_revision=None),
    )
    local_args = SimpleNamespace(
        tag="spec-io",
        profiling_mode=None,
    )
    rec_variants = build_benchmark_record(
        args=local_args,
        model_config=diverse_model_config,
        engine_config_label=str(hf_case_res.key.engine_config),
        cases=[local_no_rev_res, hf_case_res],
        correctness=correctness_mod.CorrectnessReport(
            checked=True, passed=True, match_ratio=1.0
        ),
        env={"gpu": "CPU", "torch": torch.__version__},
        peaks=HardwarePeakSpecs(bandwidth_gbs=None, tflops=None),
        cost=target_cost,
        git={"commit": "abc1234", "branch": "main", "dirty": False, "message": ""},
        warmup=0,
        repeats=1,
        engine="scheduler",
    )
    assert rec_variants.model is not None
    assert rec_variants.model.model == diverse_model_config.model
    assert rec_variants.model.revision is None
    assert rec_variants.config["revision"] is None
    assert rec_variants.cases[0].speculative_config is not None
    assert rec_variants.cases[0].speculative_config.draft_revision is None
    assert rec_variants.cases[1].speculative_config is not None
    assert rec_variants.cases[1].speculative_config.draft_model == "Qwen/Qwen3-0.6B"
    assert (
        rec_variants.cases[1].speculative_config.draft_revision
        == MODEL_REVISIONS["Qwen/Qwen3-0.6B"]
    )


def test_save_benchmark_record_does_not_merge_different_models_or_dtypes(
    tmp_path, diverse_model_config
):
    profile = WorkloadProfile(
        workload_id="custom",
        prompt_source=SyntheticPrompts(prompt_lens=(4,)),
        output_budgets=(4,),
        arrival_ms=(0.0,),
    )
    case = BenchmarkCase(
        workload_profile=profile,
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=4),
        scheduler_config=SchedulerConfig(
            max_running_requests=1,
            batching_policy=RaggedBatchConfig(32),
        ),
        suite_name="custom",
        engine="scheduler",
    )
    with open_resource_pool():
        base_res = run_case(
            model_config=diverse_model_config,
            device=torch.device("cpu"),
            case=case,
            warmup=0,
            repeats=1,
        )

    def _make_record(model_cfg: ModelConfig, scale: str):
        return build_benchmark_record(
            args=SimpleNamespace(tag="v-merge"),
            model_config=model_cfg,
            engine_config_label=str(case.engine_config),
            cases=[replace(base_res, scale=scale)],
            correctness=correctness_mod.CorrectnessReport(
                checked=True, passed=True, match_ratio=1.0
            ),
            env={"gpu": "CPU"},
            peaks=HardwarePeakSpecs(bandwidth_gbs=None, tflops=None),
            cost=None,
            git={"commit": "abc1234", "dirty": False},
            warmup=0,
            repeats=1,
            engine="scheduler",
        )

    out_path = tmp_path / "merged.json"
    cfg_a = replace(diverse_model_config, model="Qwen/Qwen3-0.6B", revision=None)
    cfg_b = replace(diverse_model_config, model="Qwen/Qwen3-4B", revision=None)
    cfg_a_fp16 = replace(cfg_a, dtype="float16")

    # 同模型同 dtype 下按 scale 归并
    save_benchmark_record(out_path, _make_record(cfg_a, "small"))
    save_benchmark_record(out_path, _make_record(cfg_a, "medium"))
    merged = load_benchmark_record(out_path)
    assert [c.scale for c in merged.cases] == ["small", "medium"]

    # 切换不同 Target Model 时不跨模型混并，覆写为新模型记录
    save_benchmark_record(out_path, _make_record(cfg_b, "large"))
    overwritten_model = load_benchmark_record(out_path)
    assert [c.scale for c in overwritten_model.cases] == ["large"]
    assert overwritten_model.model is not None
    assert overwritten_model.model.model == "Qwen/Qwen3-4B"

    # 同模型切换不同 dtype 时也不混并
    save_benchmark_record(out_path, _make_record(cfg_a, "small"))
    save_benchmark_record(out_path, _make_record(cfg_a_fp16, "medium"))
    overwritten_dtype = load_benchmark_record(out_path)
    assert [c.scale for c in overwritten_dtype.cases] == ["medium"]
    assert overwritten_dtype.model is not None
    assert overwritten_dtype.model.dtype == "torch.float16"


def test_parse_common_and_scheduler_speculative_args():
    parser = build_parser()
    args = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "dev",
            "--dtype",
            "float16",
            "--caching-method",
            "paged-kv-cache",
            "--batching-method",
            "continuous-batching",
            "--batching-policy",
            "ragged-batch",
            "--token-budget",
            "128",
            "--num-speculative-tokens",
            "4",
            "--draft-model",
            "Qwen/Qwen3-0.6B",
            "--draft-revision",
            "rev-draft",
        ]
    )
    assert args.revision is None
    assert args.dtype == "float16"
    assert args.num_speculative_tokens == 4
    assert args.draft_model == "Qwen/Qwen3-0.6B"
    assert args.draft_revision == "rev-draft"


def test_bench_scheduler_case_cli_validation_errors(
    tmp_path, monkeypatch, diverse_model_config
):
    parser = build_parser()

    # 1. 启用 --num-speculative-tokens 但缺失 --draft-model
    args_missing_draft = parser.parse_args(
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
            "--batching-policy",
            "ragged-batch",
            "--token-budget",
            "64",
            "--num-speculative-tokens",
            "4",
        ]
    )
    with pytest.raises(ValueError, match="--draft-model"):
        sched_cmd.handle_case(args_missing_draft)

    # 2. 传了 --draft-model 但未传 --num-speculative-tokens
    args_orphan_draft = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "dev",
            "--draft-model",
            "Qwen/Qwen3-0.6B",
        ]
    )
    with pytest.raises(ValueError, match="--num-speculative-tokens"):
        sched_cmd.handle_case(args_orphan_draft)

    # 3. 传了 --draft-revision 但未传 --num-speculative-tokens
    args_orphan_rev = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "dev",
            "--draft-revision",
            "rev-x",
        ]
    )
    with pytest.raises(ValueError, match="--num-speculative-tokens"):
        sched_cmd.handle_case(args_orphan_rev)

    # 4. 非 ragged-batch 策略被 validate_engine_config 拒绝
    args_bad_policy = parser.parse_args(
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
            "--batching-policy",
            "prefill-first",
            "--num-speculative-tokens",
            "4",
            "--draft-model",
            "Qwen/Qwen3-0.6B",
        ]
    )
    with pytest.raises(ValueError, match="ragged-batch"):
        sched_cmd.handle_case(args_bad_policy)

    # 5. vocab_size 不一致在加载权重前报错
    bad_vocab_cfg = _make_dummy_arch(vocab_size=diverse_model_config.vocab_size + 16)
    bad_vocab_model = Qwen3ForCausalLM(bad_vocab_cfg).eval()
    bad_vocab_dir = save_model_dir(bad_vocab_model, tmp_path / "bad_vocab_draft")
    monkeypatch.setattr(sched_cmd, "require_cuda", lambda: torch.device("cpu"))
    args_bad_vocab = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "dev",
            "--model",
            diverse_model_config.model,
            "--draft-model",
            bad_vocab_dir.model,
            "--caching-method",
            "paged-kv-cache",
            "--batching-method",
            "continuous-batching",
            "--batching-policy",
            "ragged-batch",
            "--token-budget",
            "64",
            "--num-speculative-tokens",
            "2",
        ]
    )
    with pytest.raises(ValueError, match="vocab_size"):
        sched_cmd.handle_case(args_bad_vocab)


def test_bench_lockstep_does_not_expose_draft_args():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "bench",
                "lockstep",
                "case",
                "--tag",
                "dev",
                "--draft-model",
                "Qwen/Qwen3-0.6B",
            ]
        )
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "bench",
                "lockstep",
                "case",
                "--tag",
                "dev",
                "--draft-revision",
                "rev-1",
            ]
        )


def test_handle_scheduler_case_speculative_different_and_same_dir_on_cpu(
    tmp_path, monkeypatch, diverse_model_config, small_draft_model_config
):
    parser = build_parser()
    fake_tokenizer = SimpleNamespace(encode_chat_prompt=lambda _p: [2, 5, 9, 13])

    monkeypatch.setattr(sched_cmd, "require_cuda", lambda: torch.device("cpu"))
    monkeypatch.setattr(sched_cmd, "Qwen3Tokenizer", lambda _model_dir: fake_tokenizer)
    monkeypatch.setattr(
        sched_cmd,
        "gpu_info",
        lambda _device: {"gpu": "CPU", "torch": torch.__version__},
    )

    # 1. Target 与 Draft 为不同模型（真实执行 Speculative 自对齐 + run_case + 落盘）
    out_diff = tmp_path / "spec_diff.json"
    args_diff = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "spec-diff",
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
            "--request-count",
            "2",
            "--prompt-length",
            "6",
            "--output-budget",
            "6",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--output",
            str(out_diff),
        ]
    )
    assert sched_cmd.handle_case(args_diff) == 0
    rec_diff = load_benchmark_record(out_diff, require_single_case=True)
    assert rec_diff.config["dtype"] == "torch.float32"
    assert "draft_model" not in rec_diff.config
    assert rec_diff.model_cost is not None
    assert rec_diff.model_cost["weight_bytes"] > 0
    assert rec_diff.correctness["checked"] is True
    assert rec_diff.correctness["passed"] is True
    case_rec = rec_diff.cases[0]
    assert (
        f"speculative(draft-model,model={small_draft_model_config.model},k=3)"
        in case_rec.engine_config
    )
    assert case_rec.speculative_config is not None
    assert case_rec.speculative_config.num_speculative_tokens == 3
    assert case_rec.speculative_config.draft_model == small_draft_model_config.model
    assert case_rec.speculative_metrics is not None
    assert case_rec.speculative_metrics.num_proposed_tokens.median > 0

    # 2. Target 与 Draft 同目录同精度：经 WorkerResourcePool 复用同一权重（零重复加载）
    import mini_infra.worker.resource_pool as resource_pool_mod

    orig_load_model = resource_pool_mod.load_model
    load_calls: list[str] = []

    def _counting_load_model(model_dir, device, dtype=None):
        load_calls.append(str(model_dir))
        return orig_load_model(model_dir, device, dtype=dtype)

    monkeypatch.setattr(resource_pool_mod, "load_model", _counting_load_model)

    out_same = tmp_path / "spec_same.json"
    args_same = parser.parse_args(
        [
            "bench",
            "scheduler",
            "case",
            "--tag",
            "spec-same",
            "--model",
            diverse_model_config.model,
            "--draft-model",
            diverse_model_config.model,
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
            "2",
            "--max-running-requests",
            "1",
            "--request-count",
            "1",
            "--prompt-length",
            "5",
            "--output-budget",
            "5",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--output",
            str(out_same),
        ]
    )
    assert sched_cmd.handle_case(args_same) == 0
    assert len(load_calls) == 1
    raw_same = json.loads(out_same.read_text(encoding="utf-8"))
    assert raw_same["cases"][0]["speculative_config"] == {
        "num_speculative_tokens": 2,
        "draft_model": diverse_model_config.model,
    }
    assert raw_same["cases"][0]["speculative_metrics"]["acceptance_rate"][
        "median"
    ] == pytest.approx(1.0)


def test_execution_context_forwards_dtype(monkeypatch, diverse_model_config):
    import mini_infra.bench.context as ctx_mod

    monkeypatch.setattr(ctx_mod, "require_cuda", lambda: torch.device("cpu"))
    monkeypatch.setattr(ctx_mod, "Qwen3Tokenizer", lambda _dir: object())
    monkeypatch.setattr(
        ctx_mod,
        "gpu_info",
        lambda _dev: {"gpu": "CPU", "torch": torch.__version__},
    )

    args = SimpleNamespace(
        model=diverse_model_config.model,
        revision=None,
        dtype="float16",
        peak_bandwidth_gbs=None,
        peak_tflops=None,
    )
    with BenchmarkExecutionContext.from_args(args) as ctx:
        assert ctx.model_config.dtype == "float16"
        assert ctx.model_config.torch_dtype is torch.float16
