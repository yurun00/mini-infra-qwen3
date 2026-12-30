"""Phase 4 单元测试：WorkerResourcePool 跨常驻 EngineCore 复用只读权重与 graph pool，
同时保持各实例 physical block pool 严格独占隔离（纯 CPU）。"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import mini_infra.worker.resource_pool as resource_pool_mod
from mini_infra.config import (
    BatchingMethod,
    CudaGraphMode,
    EngineConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    SpeculativeConfig,
)
from mini_infra.core import make_requests
from mini_infra.engine import create_engine_core
from mini_infra.model import ModelConfig, Qwen3Config, Qwen3ForCausalLM
from mini_infra.worker import (
    PagedBlockCache,
    get_active_resource_pool,
    open_resource_pool,
)


def _save_tiny_model_dir(
    directory: Path,
    *,
    vocab_size: int = 64,
    num_hidden_layers: int = 2,
    seed: int = 123,
    torch_dtype: str = "float32",
) -> Path:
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


def test_worker_resource_pool_model_and_graph_pool_sharing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model_dir = _save_tiny_model_dir(tmp_path / "m1", seed=11)

    resolve_calls = 0
    orig_resolve = resource_pool_mod.resolve_model_directory

    def _counted_resolve(*args, **kwargs):
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(*args, **kwargs)

    load_calls = 0
    orig_load = resource_pool_mod.load_model

    def _counted_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return orig_load(*args, **kwargs)

    graph_pool_calls = 0

    def _fake_graph_pool_handle() -> tuple[int, int]:
        nonlocal graph_pool_calls
        graph_pool_calls += 1
        return (0, graph_pool_calls)

    monkeypatch.setattr(resource_pool_mod, "resolve_model_directory", _counted_resolve)
    monkeypatch.setattr(resource_pool_mod, "load_model", _counted_load)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", _fake_graph_pool_handle)

    arch = Qwen3Config.from_model_directory(model_dir)
    assert get_active_resource_pool() is None
    with open_resource_pool() as pool:
        assert get_active_resource_pool() is pool
        # 1. dtype=None 与显式匹配 config.json 的 dtype="float32" 命中同一权重缓存；
        #    未带 resolved_dir 时池内仅解析目录一次
        m_default = pool.acquire_model(
            ModelConfig(str(model_dir), arch_config=arch), "cpu"
        )
        m_explicit = pool.acquire_model(
            ModelConfig(str(model_dir), arch_config=arch, dtype="float32"), "cpu"
        )
        assert m_default is m_explicit
        assert load_calls == 1
        assert resolve_calls == 1

        # 经 from_pretrained 构造已带 resolved_dir，零重复解析且命中同一权重缓存
        m_pretrained = pool.acquire_model(ModelConfig.from_pretrained(model_dir), "cpu")
        assert m_pretrained is m_default
        assert load_calls == 1
        assert resolve_calls == 1

        # 不同 dtype 独立加载，但复用已解析目录（不重复调用 resolve_model_directory）
        m_bf16 = pool.acquire_model(
            ModelConfig(str(model_dir), arch_config=arch, dtype="bfloat16"), "cpu"
        )
        assert m_bf16 is not m_default
        assert load_calls == 2
        assert resolve_calls == 1

        # 2. 每设备仅创建 1 次 graph pool handle
        gp1 = pool.get_graph_pool("cpu")
        gp2 = pool.get_graph_pool(torch.device("cpu"))
        assert gp1 == gp2 == (0, 1)
        assert graph_pool_calls == 1

    # 退出上下文清空内部引用并还原活跃作用域（close 幂等）
    assert get_active_resource_pool() is None
    assert not pool._models and not pool._graph_pools
    pool.close()


def test_coresident_engines_share_weights_and_isolate_kv_pools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """两常驻 EngineCore 共享 Target 只读权重并各自独占 physical block pool；交错
    A -> A -> B -> A 时，B 的写入绝不影响 A 的私有 KV 池与 prefix cache。"""
    target_dir = _save_tiny_model_dir(
        tmp_path / "target", vocab_size=64, num_hidden_layers=2, seed=41
    )
    draft_dir = _save_tiny_model_dir(
        tmp_path / "draft", vocab_size=64, num_hidden_layers=2, seed=82
    )
    model_cfg = ModelConfig.from_pretrained(target_dir, dtype="float32")

    load_calls = 0
    orig_load = resource_pool_mod.load_model

    def _counted_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return orig_load(*args, **kwargs)

    kv_cache_init_calls = 0
    orig_kv_init = PagedBlockCache.__init__

    def _counted_kv_init(self, *args, **kwargs):
        nonlocal kv_cache_init_calls
        kv_cache_init_calls += 1
        return orig_kv_init(self, *args, **kwargs)

    monkeypatch.setattr(resource_pool_mod, "load_model", _counted_load)
    monkeypatch.setattr(PagedBlockCache, "__init__", _counted_kv_init)

    base_cfg = EngineConfig(
        PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=1,
            batching_policy=RaggedBatchConfig(token_budget=16),
        ),
    )
    spec_cfg = dataclasses.replace(
        base_cfg,
        speculative_config=SpeculativeConfig(
            num_speculative_tokens=3, model=str(draft_dir)
        ),
    )

    reqs_a = make_requests([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 7, 8]], [4, 4])
    reqs_b = make_requests([[21, 22, 23, 24, 25, 26], [31, 32, 33, 34, 35, 36]], [4, 4])

    with (
        open_resource_pool(),
        create_engine_core(base_cfg, model_cfg, "cpu", reqs_a) as engine_a,
        create_engine_core(spec_cfg, model_cfg, "cpu", reqs_b) as engine_b,
    ):
        # Target 权重零拷贝共享；各自独占 physical block pool（天然隔离）
        assert engine_a.worker.model_runner.model is engine_b.worker.model_runner.model
        assert (
            engine_a.worker.model_runner._require_block_cache()
            is not engine_b.worker.model_runner._require_block_cache()
        )
        assert engine_b.worker.drafter is not None
        assert (
            engine_b.worker.drafter.runner._require_block_cache()
            is not engine_b.worker.model_runner._require_block_cache()
        )
        # 仅加载 1 次 Target + 1 次 Draft；各自独立分配 KV 池（A Target + B Target/Draft）
        assert load_calls == 2
        assert kv_cache_init_calls == 3

        # 1. A 首跑（冷启动）：req 0 缓存块 0，req 1 命中 4 token
        res_a_cold = engine_a.run(
            reqs_a, stop_on_eos=False, should_reset_prefix_cache=False
        )
        # 2. A 连跑：命中完整 8 token
        res_a_warm = engine_a.run(
            reqs_a, stop_on_eos=False, should_reset_prefix_cache=False
        )
        # 3. B 写入自己的私有 KV 池
        res_b = engine_b.run(reqs_b, stop_on_eos=False, should_reset_prefix_cache=False)
        # 4. A 再跑：私有池未被 B 覆写，仍保持 8 token 命中且输出严格等价
        res_a_after_b = engine_a.run(
            reqs_a, stop_on_eos=False, should_reset_prefix_cache=False
        )
        # B 同样与 A 在 reqs_a 上贪心等价
        res_b_on_a = engine_b.run(
            reqs_a, stop_on_eos=False, should_reset_prefix_cache=False
        )

    p_cold = res_a_cold.memory.kv_cache.paged_cache
    p_warm = res_a_warm.memory.kv_cache.paged_cache
    p_after_b = res_a_after_b.memory.kv_cache.paged_cache
    assert p_cold is not None and p_warm is not None and p_after_b is not None
    assert p_cold.initial_prefix_cache_hit_tokens == 4
    assert p_warm.initial_prefix_cache_hit_tokens == 8
    assert p_after_b.initial_prefix_cache_hit_tokens == 8

    expected_tokens = [s.token_ids for s in res_a_cold.sequences]
    assert [s.token_ids for s in res_a_warm.sequences] == expected_tokens
    assert [s.token_ids for s in res_a_after_b.sequences] == expected_tokens
    assert [s.token_ids for s in res_b_on_a.sequences] == expected_tokens
    assert res_b.speculative_metrics is not None


def test_coresident_speculative_engines_share_draft_weights_and_graph_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """两个带不同 k 与 CUDA Graph 模式的 Speculative EngineCore 并存时，复用 Target/Draft
    权重与单一 graph pool handle，且各自独占 KV 池。"""
    import mini_infra.worker.model_runner as model_runner_mod
    from mini_infra.worker import ModelRunner

    pool_counter = [0]
    pools_seen: list[tuple[int, int] | None] = []

    def _fake_pool_handle() -> tuple[int, int]:
        pool_counter[0] += 1
        return (0, pool_counter[0])

    class _FakeFullWrapper:
        def __init__(self, pool=None) -> None:
            pools_seen.append(pool)
            self._captured: dict[int, tuple[object, object]] = {}

        def warmup(self, runnable, inputs) -> None:
            runnable(inputs)

        def capture(self, runnable, inputs) -> None:
            self._captured[inputs.input_ids.shape[0]] = (runnable, inputs)

        def replay(self, batch_size: int):
            runnable, inputs = self._captured[batch_size]
            return runnable(inputs)  # type: ignore[operator]

    class _FakePiecewiseWrapper:
        def __init__(self, *args, pool=None, num_layers: int = 1, **kwargs) -> None:
            pools_seen.append(pool)
            self.num_segments = num_layers + 1
            self.workspace_bytes = 64
            self._model: torch.nn.Module | None = None
            self._inputs: dict[int, object] = {}

        def warmup(self, model, inputs) -> None:
            self._model = model

        def capture(self, model, inputs) -> None:
            self._model = model
            self._inputs[inputs.input_ids.shape[0]] = inputs

        def replay(self, num_padded_tokens, attn_metadata, attn_backend, kv_pools):
            assert self._model is not None
            inputs = self._inputs[num_padded_tokens]
            n = attn_metadata.slot_mapping.shape[0]
            return self._model(
                inputs.input_ids[:n],  # type: ignore[attr-defined]
                position_ids=inputs.position_ids[:n],  # type: ignore[attr-defined]
                attn_metadata=attn_metadata,
                attn_backend=attn_backend,
                kv_pools=kv_pools,
            )

    orig_init = ModelRunner.__init__

    def _allow_cpu_cudagraph_init(self, *args, cudagraph_mode="none", **kwargs):
        resolved_mode = CudaGraphMode.from_str(cudagraph_mode)
        orig_init(self, *args, cudagraph_mode="none", **kwargs)
        self.cudagraph_mode = resolved_mode

    monkeypatch.setattr(torch.cuda, "graph_pool_handle", _fake_pool_handle)
    monkeypatch.setattr(model_runner_mod, "CudaGraphWrapper", _FakeFullWrapper)
    monkeypatch.setattr(
        model_runner_mod, "PiecewiseCudaGraphWrapper", _FakePiecewiseWrapper
    )
    monkeypatch.setattr(ModelRunner, "__init__", _allow_cpu_cudagraph_init)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device=None: 0)

    target_dir = _save_tiny_model_dir(tmp_path / "target", vocab_size=64, seed=55)
    draft_dir = _save_tiny_model_dir(
        tmp_path / "draft", vocab_size=64, num_hidden_layers=1, seed=99
    )
    model_cfg = ModelConfig.from_pretrained(target_dir, dtype="float32")
    reqs = make_requests([[2, 4, 6, 8, 10, 12], [2, 4, 6, 8, 14, 16]], [5, 4])

    base_cfg = EngineConfig(
        PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=2,
            batching_policy=RaggedBatchConfig(token_budget=16),
        ),
    )
    cfg_1 = dataclasses.replace(
        base_cfg,
        cudagraph_mode=CudaGraphMode.FULL_DECODE,
        speculative_config=SpeculativeConfig(
            num_speculative_tokens=2, model=str(draft_dir)
        ),
    )
    cfg_2 = dataclasses.replace(
        base_cfg,
        cudagraph_mode=CudaGraphMode.FULL_AND_PIECEWISE,
        speculative_config=SpeculativeConfig(
            num_speculative_tokens=4, model=str(draft_dir)
        ),
    )

    with (
        open_resource_pool(),
        create_engine_core(cfg_1, model_cfg, "cpu", reqs) as e1,
        create_engine_core(cfg_2, model_cfg, "cpu", reqs) as e2,
    ):
        assert e1.worker.model_runner.model is e2.worker.model_runner.model
        assert e1.worker.drafter is not None and e2.worker.drafter is not None
        assert e1.worker.drafter.runner.model is e2.worker.drafter.runner.model
        assert (
            e1.worker.model_runner._require_block_cache()
            is not e2.worker.model_runner._require_block_cache()
        )
        assert (
            e1.worker.drafter.runner._require_block_cache()
            is not e2.worker.drafter.runner._require_block_cache()
        )
        # 两个引擎的 Target/Draft Full + Piecewise wrapper 全部共享同一个 graph pool
        assert pool_counter[0] == 1
        assert len(pools_seen) == 6
        assert set(pools_seen) == {(0, 1)}

        r1 = e1.run(reqs, stop_on_eos=False)
        r2 = e2.run(reqs, stop_on_eos=False)
        r1_again = e1.run(reqs, stop_on_eos=False)

    assert [s.token_ids for s in r1.sequences] == [s.token_ids for s in r2.sequences]
    assert [s.token_ids for s in r1.sequences] == [
        s.token_ids for s in r1_again.sequences
    ]
