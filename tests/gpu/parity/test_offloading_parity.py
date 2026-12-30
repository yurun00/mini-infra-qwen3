"""GPU 端到端测试：KV Cache Offloading 的全步数值等价性、硬件重叠、CUDA Graph 与显存回收。

与 Phase 2 的 tests/gpu/test_kv_offloading_worker_gpu.py（Worker 级单测）互补，本套件
聚焦 EngineCore 端到端场景：
1. Tiny 模型（CUDA float32，eager & flash × 4 种 CudaGraphMode）：
   - L1 淘汰 -> CPU L2 跨请求命中（sync_load 快路径 + async_load 硬件重叠路径）；
   - 受限 physical block pool 真实 recompute 抢占后经 CPU L2 恢复；
   - 100% Token 一致、全步 Logits 最大绝对误差 <= 1e-4，且断言实际 CUDA Graph 重放；
2. 显存引用计数回收：gc.disable() 下 run_scheduler 释放结果后显存归零，证明无引用环；
3. 真实权重 Qwen/Qwen3-0.6B（float32）：经 `mini-infra verify offloading` CLI 覆盖
   `eager + none` 与 `flash + full-and-piecewise`。

运行：pytest tests/gpu/parity/test_offloading_parity.py
"""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch

from mini_infra.cli import main
from mini_infra.config import (
    AttentionBackendKind,
    BatchingMethod,
    CudaGraphMode,
    EngineConfig,
    KVOffloadingConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
)
from mini_infra.core import make_requests
from mini_infra.device import synchronize
from mini_infra.engine import run_scheduler
from mini_infra.model import (
    DEFAULT_MODEL_ID,
    ModelConfig,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from mini_infra.verification.numerics import FLOAT32_LOGITS_ATOL
from mini_infra.verification.parity.compare_offloading import run_compare_offloading
from mini_infra.verification.smoke import save_model_dir
from mini_infra.worker import (
    CudaGraphWrapper,
    PiecewiseCudaGraphWrapper,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU"),
]


def _build_tiny_gpu_model_config(directory: Path) -> ModelConfig:
    """构造满足 FlashAttention head_dim=16 约束的 Tiny CUDA float32 模型目录。"""
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype="float32",
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=0.5)
    return save_model_dir(model, directory / "tiny_offload_model")


@pytest.mark.parametrize("attention_backend", ["eager", "flash"])
@pytest.mark.parametrize(
    "cudagraph_mode",
    [
        CudaGraphMode.NONE,
        CudaGraphMode.FULL_DECODE,
        CudaGraphMode.PIECEWISE,
        CudaGraphMode.FULL_AND_PIECEWISE,
    ],
)
def test_tiny_offloading_cudagraph_and_backend_gpu_parity(
    attention_backend: AttentionBackendKind,
    cudagraph_mode: CudaGraphMode,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CUDA float32：覆盖 eager/flash × 4 种 CudaGraphMode 的三场景全步 Logits Parity。"""
    device = torch.device("cuda")
    model_config = _build_tiny_gpu_model_config(tmp_path)

    full_replays: list[int] = []
    piecewise_replays: list[int] = []
    orig_full_replay = CudaGraphWrapper.replay
    orig_piecewise_replay = PiecewiseCudaGraphWrapper.replay

    def spy_full_replay(self: CudaGraphWrapper, batch_size: int):  # type: ignore[no-untyped-def]
        full_replays.append(batch_size)
        return orig_full_replay(self, batch_size)

    def spy_piecewise_replay(
        self: PiecewiseCudaGraphWrapper,
        num_tokens: int,
        *args: object,
        **kwargs: object,
    ):  # type: ignore[no-untyped-def]
        piecewise_replays.append(num_tokens)
        return orig_piecewise_replay(self, num_tokens, *args, **kwargs)

    monkeypatch.setattr(CudaGraphWrapper, "replay", spy_full_replay)
    monkeypatch.setattr(PiecewiseCudaGraphWrapper, "replay", spy_piecewise_replay)

    shared_prefix = [3, 5, 7, 11, 13, 17, 19, 23]  # block_size=4 下恰为 2 个满块
    result = run_compare_offloading(
        model_config,
        device,
        shared_seq_a=[*shared_prefix, 29],
        shared_seq_c=[*shared_prefix, 61],
        evictor_seq=list(range(40, 69)),  # 29 Token = 8 块
        filler_seq=[71, 72, 73],
        preempt_seqs=(
            [3, 5, 7, 11, 13, 17, 19, 23, 29, 31],
            [37, 41, 43, 47, 53, 59, 61, 67, 71, 73],
        ),
        max_new_tokens=4,
        token_budget=16,
        block_size=4,
        num_cpu_blocks=16,
        attention_backend=attention_backend,
        cudagraph_mode=cudagraph_mode,
        eos_token_id=-1,
    )

    assert result["all_tokens_match"] is True
    assert result["max_all_steps_logit_error"] <= FLOAT32_LOGITS_ATOL

    sync_case = result["scenarios"]["l1_eviction_sync_load"]
    assert sync_case["is_logits_finite"] is True
    assert sync_case["per_request_initial_external_cache_hit_tokens"] == [0, 0, 8]
    sync_om = sync_case["offloading_metrics"]
    assert sync_om["initial_offload_hit_tokens"] == 8
    assert sync_om["num_sync_load_jobs"] >= 1
    assert sync_om["is_cpu_pinned"] is True
    assert sync_om["transfer_backend"] in ("cu_memcpy_batch", "triton_batch")

    async_case = result["scenarios"]["l1_eviction_async_load"]
    assert async_case["is_logits_finite"] is True
    assert async_case["per_request_initial_external_cache_hit_tokens"] == [0, 0, 0, 8]
    async_om = async_case["offloading_metrics"]
    assert async_om["initial_offload_hit_tokens"] == 8
    assert async_om["num_async_load_jobs"] >= 1
    assert async_om["num_overlapped_steps"] >= 1

    preempt_case = result["scenarios"]["preemption_l2_recovery"]
    assert preempt_case["is_logits_finite"] is True
    assert preempt_case["num_preemptions"] >= 1
    assert preempt_case["offloading_metrics"]["num_stored_blocks"] >= 4
    assert preempt_case["offloading_metrics"]["num_loaded_blocks"] >= 1

    if cudagraph_mode is CudaGraphMode.FULL_AND_PIECEWISE:
        assert len(full_replays) > 0
        assert len(piecewise_replays) > 0
    elif cudagraph_mode is CudaGraphMode.FULL_DECODE:
        assert len(full_replays) > 0
        assert len(piecewise_replays) == 0
    elif cudagraph_mode is CudaGraphMode.PIECEWISE:
        assert len(full_replays) == 0
        assert len(piecewise_replays) > 0
    else:
        assert len(full_replays) == 0
        assert len(piecewise_replays) == 0


def test_offloading_cudagraph_releases_gpu_memory_without_gc(tmp_path: Path) -> None:
    """gc.disable() 下验证 KV Offloading + flash + FULL_AND_PIECEWISE 结束即释放显存。"""
    device = torch.device("cuda")
    model_config = _build_tiny_gpu_model_config(tmp_path)
    prefix = [3, 5, 7, 11, 13, 17, 19, 23]
    requests = make_requests(
        [[*prefix, 29], list(range(40, 57)), [*prefix, 61]],
        [3, 1, 3],
    )
    cfg = EngineConfig(
        PagedCacheConfig(block_size=4, num_blocks=6, is_prefix_caching_enabled=True),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=1,
            batching_policy=RaggedBatchConfig(token_budget=16),
        ),
        attention_backend="flash",
        cudagraph_mode=CudaGraphMode.FULL_AND_PIECEWISE,
        kv_offloading_config=KVOffloadingConfig(num_cpu_blocks=8),
    )

    # 先预热一次消除 Triton / cuBLAS 首次上下文一次性分配
    run_scheduler(cfg, model_config, device, requests, eos_token_id=-1, stop_on_eos=False)
    gc.collect()
    synchronize(device)

    was_gc_enabled = gc.isenabled()
    gc.disable()
    try:
        before_bytes = torch.cuda.memory_allocated(device)
        res = run_scheduler(
            cfg, model_config, device, requests, eos_token_id=-1, stop_on_eos=False
        )
        assert res.offloading_metrics is not None
        assert res.offloading_metrics.initial_offload_hit_tokens == 8
        del res
        synchronize(device)
        after_bytes = torch.cuda.memory_allocated(device)
        assert after_bytes == before_bytes
    finally:
        if was_gc_enabled:
            gc.enable()


@pytest.mark.parametrize(
    ("attention_backend", "cudagraph_mode"),
    [
        ("eager", CudaGraphMode.NONE.value),
        ("flash", CudaGraphMode.FULL_AND_PIECEWISE.value),
    ],
)
def test_real_weight_qwen3_0_6b_offloading_cli_parity(
    attention_backend: AttentionBackendKind,
    cudagraph_mode: str,
) -> None:
    """真实权重 Qwen3-0.6B（float32）：CLI `mini-infra verify offloading` 对齐校验。"""
    exit_code = main(
        [
            "verify",
            "offloading",
            "--model",
            DEFAULT_MODEL_ID,
            "--max-new-tokens",
            "6",
            "--token-budget",
            "128",
            "--block-size",
            "16",
            "--num-cpu-blocks",
            "64",
            "--attention-backend",
            attention_backend,
            "--cudagraph-mode",
            cudagraph_mode,
            "--dtype",
            "float32",
        ]
    )
    assert exit_code == 0
