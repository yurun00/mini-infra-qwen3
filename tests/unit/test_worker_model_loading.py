"""Phase 3 单元测试：ModelConfig、Worker load_model() 与纯配置 EngineCore（纯 CPU）。"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from mini_infra.config import (
    BatchingMethod,
    EngineConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    SpeculativeConfig,
)
from mini_infra.core import make_requests
from mini_infra.engine import (
    EngineCore,
    EngineLayout,
    create_engine_core,
)
from mini_infra.model import ModelConfig, Qwen3Config, Qwen3ForCausalLM
from mini_infra.profiling import ProfilerConfig
from mini_infra.worker import ModelRunner, Worker, open_resource_pool


def _save_tiny_model_dir(
    directory: Path,
    *,
    vocab_size: int = 64,
    num_hidden_layers: int = 2,
    seed: int = 123,
    torch_dtype: str = "float32",
) -> Path:
    """在临时目录落盘真实 config.json 与 model.safetensors 供 load_model() 端到端加载。"""
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype=torch_dtype,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    (directory / "config.json").write_text(
        json.dumps(dataclasses.asdict(cfg)), encoding="utf-8"
    )
    weights = {
        key: tensor.detach().cpu().contiguous()
        for key, tensor in model.state_dict().items()
        if key != "lm_head.weight"
    }
    save_file(weights, str(directory / "model.safetensors"))
    return directory


def test_model_config_validation_and_dtype_resolution(tmp_path: Path):
    model_dir = _save_tiny_model_dir(
        tmp_path / "m", vocab_size=64, seed=7, torch_dtype="bfloat16"
    )
    arch = Qwen3Config.from_model_directory(model_dir)

    # 1. from_pretrained 一次解析目录、arch_config、vocab_size 与默认/覆盖 dtype
    cfg_default = ModelConfig.from_pretrained(model_dir)
    assert cfg_default.arch_config == arch
    assert cfg_default.vocab_size == 64
    assert cfg_default.resolved_dir == str(model_dir.resolve())
    assert cfg_default.dtype is None
    assert cfg_default.torch_dtype is torch.bfloat16

    assert (
        ModelConfig.from_pretrained(model_dir, dtype="float32").torch_dtype
        is torch.float32
    )
    assert (
        ModelConfig("Qwen/Qwen3-0.6B", arch_config=arch, dtype="float32").torch_dtype
        is torch.float32
    )
    assert (
        ModelConfig("Qwen/Qwen3-0.6B", arch_config=arch, dtype="bfloat16").torch_dtype
        is torch.bfloat16
    )
    assert (
        ModelConfig("Qwen/Qwen3-0.6B", arch_config=arch, dtype="float16").torch_dtype
        is torch.float16
    )
    assert ModelConfig("Qwen/Qwen3-0.6B", arch_config=arch).torch_dtype is torch.bfloat16
    with pytest.raises(ValueError, match="model 不能为空"):
        ModelConfig("   ", arch_config=arch)
    with pytest.raises(ValueError, match="revision 不能为空"):
        ModelConfig("Qwen/Qwen3-0.6B", arch_config=arch, revision=" ")
    with pytest.raises(ValueError, match="不支持的模型 dtype"):
        ModelConfig("Qwen/Qwen3-0.6B", arch_config=arch, dtype="int8")
    with pytest.raises(ValueError, match="model 不能为空"):
        ModelConfig.from_pretrained("   ")
    with pytest.raises(ValueError, match="revision 不能为空"):
        ModelConfig.from_pretrained("Qwen/Qwen3-0.6B", revision=" ")
    with pytest.raises(ValueError, match="不支持的模型 dtype"):
        ModelConfig.from_pretrained("Qwen/Qwen3-0.6B", dtype="int8")


def test_resolve_device_normalizes_unindexed_cuda(monkeypatch: pytest.MonkeyPatch):
    from mini_infra.device import resolve_device

    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cuda", 1)) == torch.device("cuda", 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert resolve_device("cuda") == torch.device("cuda", 0)
    assert resolve_device(torch.device("cuda")) == torch.device("cuda", 0)


def test_worker_config_driven_loading_and_guards(tmp_path: Path):
    target_dir = _save_tiny_model_dir(tmp_path / "target", vocab_size=64, seed=11)
    draft_dir = _save_tiny_model_dir(
        tmp_path / "draft", vocab_size=64, num_hidden_layers=1, seed=22
    )
    bad_vocab_dir = _save_tiny_model_dir(
        tmp_path / "bad_vocab", vocab_size=72, num_hidden_layers=1, seed=33
    )

    target_cfg = ModelConfig.from_pretrained(target_dir, dtype="float32")
    base_worker_cfg = EngineConfig(
        kv_cache_config=PagedCacheConfig(block_size=4),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            batching_policy=RaggedBatchConfig(token_budget=16)
        ),
    )

    # 1. 启用 speculative_config 但未指定 model 时在加载权重前即报错
    with pytest.raises(ValueError, match="speculative_config.model"):
        Worker(
            dataclasses.replace(
                base_worker_cfg,
                speculative_config=SpeculativeConfig(num_speculative_tokens=3),
            ),
            target_cfg,
            "cpu",
        )

    # 2. 异构 Target + Draft 在 __init__ 即加载完成，各自独立权重；close() 后释放自有
    #    资源池并拒绝访问已释放属性
    worker = Worker(
        dataclasses.replace(
            base_worker_cfg,
            speculative_config=SpeculativeConfig(
                num_speculative_tokens=3, model=str(draft_dir)
            ),
        ),
        target_cfg,
        "cpu",
    )
    assert worker.has_drafter and worker.drafter is not None
    assert worker.model_runner.dtype is torch.float32
    assert worker.drafter.runner.model is not worker.model_runner.model
    assert worker.drafter.runner.model.config.num_hidden_layers == 1
    assert worker.model_runner.model.config.num_hidden_layers == 2
    assert worker.model_runner._resource_pool is worker._resource_pool
    assert worker.drafter.runner._resource_pool is worker._resource_pool
    worker.close()
    assert not worker._resource_pool._models
    with pytest.raises(RuntimeError, match="已关闭"):
        _ = worker.model_runner.model
    with pytest.raises(RuntimeError, match="已关闭"):
        _ = worker.model_runner.dtype
    with pytest.raises(RuntimeError, match="已关闭"):
        _ = worker.model_runner.attn_metadata_builder
    with pytest.raises(RuntimeError, match="已关闭"):
        _ = worker.drafter.runner.model

    # 3. 自草稿（同目录同精度）：无需外部 pool 也通过自有 WorkerResourcePool 零拷贝复用
    self_draft_worker = Worker(
        dataclasses.replace(
            base_worker_cfg,
            speculative_config=SpeculativeConfig(
                num_speculative_tokens=3, model=str(target_dir)
            ),
        ),
        target_cfg,
        "cpu",
    )
    assert self_draft_worker.drafter is not None
    assert self_draft_worker.drafter.runner.model is self_draft_worker.model_runner.model
    self_draft_worker.close()

    # 3b. 同目录但不同 dtype（显式覆盖 float32 vs config.json 默认 bfloat16）时不得误复用
    bf16_dir = _save_tiny_model_dir(
        tmp_path / "bf16_model", vocab_size=64, seed=44, torch_dtype="bfloat16"
    )
    with open_resource_pool() as mixed_pool:
        fp32_runner = ModelRunner(
            ModelConfig.from_pretrained(bf16_dir, dtype="float32"), "cpu", block_size=4
        )
        bf16_runner = ModelRunner(
            ModelConfig.from_pretrained(bf16_dir, dtype=None), "cpu", block_size=4
        )
        assert fp32_runner.dtype is torch.float32
        assert bf16_runner.dtype is torch.bfloat16
        assert fp32_runner.model is not bf16_runner.model
        assert len(mixed_pool._models) == 2
        fp32_runner.close()
        bf16_runner.close()

    # 4. Draft 与 Target vocab_size 不一致在构造期即报错
    with pytest.raises(ValueError, match="vocab_size"):
        Worker(
            dataclasses.replace(
                base_worker_cfg,
                speculative_config=SpeculativeConfig(
                    num_speculative_tokens=2, model=str(bad_vocab_dir)
                ),
            ),
            target_cfg,
            "cpu",
        )

    # 5. 作用域内共享的 WorkerResourcePool 不因单个 Runner/Worker close() 被清空
    with open_resource_pool() as shared_pool:
        pooled_runner = ModelRunner(target_cfg, "cpu", block_size=4)
        pooled_runner.close()
        assert len(shared_pool._models) == 1
        pooled_worker = Worker(base_worker_cfg, target_cfg, "cpu")
        pooled_worker.close()
        assert len(shared_pool._models) == 1
    assert not shared_pool._models


def test_pure_config_engine_core_end_to_end_speculative_and_warmup_profiling(
    tmp_path: Path,
):
    target_dir = _save_tiny_model_dir(tmp_path / "target", vocab_size=64, seed=101)
    draft_dir = _save_tiny_model_dir(
        tmp_path / "draft", vocab_size=64, num_hidden_layers=1, seed=202
    )
    model_cfg = ModelConfig.from_pretrained(target_dir, dtype="float32")
    requests = make_requests([[1, 2, 3, 4, 5], [6, 7, 8, 9]], [5, 4])

    base_cfg = EngineConfig(
        PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=2,
            batching_policy=RaggedBatchConfig(token_budget=16),
        ),
    )

    # 1. 纯配置 EngineCore 无 self.model / self.profiler 属性；warmup should_profile=False
    #    跳过 Profiler
    with create_engine_core(
        base_cfg,
        model_cfg,
        "cpu",
        requests,
        profiler_config=ProfilerConfig(report_top_kernels=5),
    ) as engine:
        assert not hasattr(engine, "model")
        assert not hasattr(engine, "profiler")
        warmup_res = engine.run(
            requests,
            stop_on_eos=False,
            should_reset_prefix_cache=True,
            should_profile=False,
        )
        assert warmup_res.op_breakdown is None
        measured_res = engine.run(
            requests,
            stop_on_eos=False,
            should_reset_prefix_cache=True,
            should_profile=True,
        )
        assert measured_res.op_breakdown is not None
        assert measured_res.op_breakdown.total_ms > 0
    # close() 后由 Worker.close() 统一释放 Profiler 持有的模型引用
    from mini_infra.profiling import NULL_PROFILER

    assert engine.worker.profiler is NULL_PROFILER

    # 2. 纯配置 Speculative Decoding：仅由 speculative_config.model 驱动，输出与基线一致
    spec_cfg = dataclasses.replace(
        base_cfg,
        speculative_config=SpeculativeConfig(
            num_speculative_tokens=3, model=str(draft_dir)
        ),
    )
    with create_engine_core(spec_cfg, model_cfg, "cpu", requests) as spec_engine:
        assert not hasattr(spec_engine, "model")
        assert spec_engine.worker.has_drafter
        spec_res = spec_engine.run(
            requests, stop_on_eos=False, should_reset_prefix_cache=True
        )
    assert [s.token_ids for s in spec_res.sequences] == [
        s.token_ids for s in measured_res.sequences
    ]
    assert spec_res.speculative_metrics is not None
    assert spec_res.speculative_metrics.num_proposed_tokens > 0

    # 3. 纯配置 EngineCore 启用 speculative_config 但未指定 model 时必须报错
    missing_model_spec = SpeculativeConfig(num_speculative_tokens=3)
    with pytest.raises(ValueError, match="speculative_config.model"):
        EngineCore(
            engine_config=dataclasses.replace(
                base_cfg, speculative_config=missing_model_spec
            ),
            model_config=model_cfg,
            device="cpu",
            layout=EngineLayout(
                num_blocks=16,
                max_blocks_per_req=4,
                max_running_requests=2,
            ),
        )
