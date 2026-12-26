"""GPU 测试：Greedy Speculative Decoding 的数值等价性、CUDA Graph 路径与显存回收。

覆盖：
1. Tiny 异构模型（CUDA float32，eager & flash，全部 4 种 CudaGraphMode）：
   - 与标准 ragged-batch 基线 100% Token 一致、首 Token Logits 误差 <= 1e-4；
   - FULL_AND_PIECEWISE 下断言 Draft 续步命中 Full Decode CUDA Graph（CudaGraphWrapper）
     且 Target Verify / Prefill 命中 Piecewise CUDA Graph（PiecewiseCudaGraphWrapper）；
2. 显存引用计数回收：gc.disable() 下 run_scheduler 返回并释放结果后显存归零，证明无
   Runner / DraftModelProposer / CUDA Graph 引用环；
3. 真实权重验证：
   - Qwen/Qwen3-0.6B（float32 + flash + full-and-piecewise）经 CLI 与
     execute_compare_speculative_decoding 校验；
   - Qwen/Qwen3-4B + Qwen/Qwen3-0.6B（float16，本地已缓存 4B 权重时自动执行，否则跳过）。

运行：pytest tests/gpu/parity/test_speculative_decoding_parity.py
"""

from __future__ import annotations

import gc
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from mini_infra.cli import main
from mini_infra.config import (
    AttentionBackendKind,
    BatchingMethod,
    CudaGraphMode,
    EngineConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    SpeculativeConfig,
)
from mini_infra.core import make_requests
from mini_infra.device import synchronize
from mini_infra.engine import run_scheduler
from mini_infra.model import (
    DEFAULT_DRAFT_MODEL_ID,
    DEFAULT_MODEL_ID,
    DEFAULT_TARGET_MODEL_ID,
    MODEL_REVISIONS,
    ModelConfig,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from mini_infra.verification.numerics import first_token_logit_errors
from mini_infra.verification.parity.compare_speculative_decoding import (
    execute_compare_speculative_decoding,
)
from mini_infra.verification.smoke import save_model_dir
from mini_infra.worker import (
    CudaGraphWrapper,
    PiecewiseCudaGraphWrapper,
    open_resource_pool,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU"),
]


def _build_tiny_target_and_draft_configs(
    directory: Path,
) -> tuple[ModelConfig, ModelConfig]:
    """构造满足 FlashAttention head_dim=16 约束的异构 Target 与 Draft Tiny 模型目录。"""
    torch.manual_seed(0)
    target_cfg = Qwen3Config(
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
    target = Qwen3ForCausalLM(target_cfg).eval()
    with torch.no_grad():
        for param in target.parameters():
            param.normal_(std=0.5)

    torch.manual_seed(99)
    draft_cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype="float32",
        tie_word_embeddings=False,
    )
    draft = Qwen3ForCausalLM(draft_cfg).eval()
    with torch.no_grad():
        for param in draft.parameters():
            param.normal_(std=0.5)
    return (
        save_model_dir(target, directory / "target"),
        save_model_dir(draft, directory / "draft"),
    )


def _is_hf_model_cached(model_id: str) -> bool:
    """检查 HuggingFace 本地缓存中是否已存在指定模型权重（不触发联网下载）。"""
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=model_id,
            revision=MODEL_REVISIONS.get(model_id),
            local_files_only=True,
        )
        return True
    except Exception:  # noqa: BLE001
        return False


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
def test_tiny_heterogeneous_speculative_cudagraph_gpu_parity(
    attention_backend: AttentionBackendKind,
    cudagraph_mode: CudaGraphMode,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CUDA float32：覆盖 eager/flash × 4 种 CudaGraphMode 的异构 Speculative Parity。"""
    device = torch.device("cuda")
    target_model_cfg, draft_model_cfg = _build_tiny_target_and_draft_configs(tmp_path)

    requests = make_requests(
        [
            [3, 11, 27, 42, 7, 19, 31],
            [5],
            [12, 24, 36, 48],
            [8, 16, 32, 64, 96],
        ],
        [10, 8, 2, 11],
        arrival_times_ms=[0.0, 0.0, 1.0, 1.0],
    )
    base_cfg = EngineConfig(
        PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=4,
            batching_policy=RaggedBatchConfig(token_budget=16),
        ),
        attention_backend=attention_backend,
    )
    with open_resource_pool():
        baseline = run_scheduler(
            base_cfg,
            target_model_cfg,
            device,
            requests,
            eos_token_id=-1,
            stop_on_eos=False,
            should_capture_first_token_logits=True,
        )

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

        spec_cfg = replace(
            base_cfg,
            cudagraph_mode=cudagraph_mode,
            speculative_config=SpeculativeConfig(
                num_speculative_tokens=4, model=draft_model_cfg.model
            ),
        )
        spec_res = run_scheduler(
            spec_cfg,
            target_model_cfg,
            device,
            requests,
            eos_token_id=-1,
            stop_on_eos=False,
            should_capture_first_token_logits=True,
        )

    assert [s.token_ids for s in spec_res.sequences] == [
        s.token_ids for s in baseline.sequences
    ]
    logit_errors = first_token_logit_errors(baseline, spec_res)
    assert max(logit_errors.values()) <= 1e-4
    sm = spec_res.speculative_metrics
    assert sm is not None and sm.num_request_verify_events > 0

    if cudagraph_mode is CudaGraphMode.FULL_AND_PIECEWISE:
        # Draft 续步走 Full Decode CUDA Graph，Target Verify / Prefill 走 Piecewise 图
        assert len(full_replays) > 0
        assert len(piecewise_replays) > 0
    elif cudagraph_mode is CudaGraphMode.FULL_DECODE:
        assert len(full_replays) > 0
        assert len(piecewise_replays) == 0
    elif cudagraph_mode is CudaGraphMode.PIECEWISE:
        assert len(full_replays) == 0
        assert len(piecewise_replays) > 0


def test_speculative_cudagraph_releases_gpu_memory_without_gc(tmp_path: Path) -> None:
    """gc.disable() 下验证 Speculative + FULL_AND_PIECEWISE 结束即按引用计数归零释放。"""
    device = torch.device("cuda")
    target_model_cfg, draft_model_cfg = _build_tiny_target_and_draft_configs(tmp_path)
    requests = make_requests([[3, 11, 27, 42], [9, 18, 27, 36]], [8, 8])
    cfg = EngineConfig(
        PagedCacheConfig(block_size=4),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=2,
            batching_policy=RaggedBatchConfig(token_budget=16),
        ),
        attention_backend="flash",
        cudagraph_mode=CudaGraphMode.FULL_AND_PIECEWISE,
        speculative_config=SpeculativeConfig(
            num_speculative_tokens=3, model=draft_model_cfg.model
        ),
    )

    # 先预热一次消除 Triton / cuBLAS 首次上下文一次性分配
    run_scheduler(cfg, target_model_cfg, device, requests)
    gc.collect()
    synchronize(device)

    was_gc_enabled = gc.isenabled()
    gc.disable()
    try:
        before_bytes = torch.cuda.memory_allocated(device)
        res = run_scheduler(cfg, target_model_cfg, device, requests)
        assert res.speculative_metrics is not None
        del res
        synchronize(device)
        after_bytes = torch.cuda.memory_allocated(device)
        assert after_bytes == before_bytes
    finally:
        if was_gc_enabled:
            gc.enable()


def test_real_weight_qwen3_0_6b_speculative_flash_cudagraph_cli_parity() -> None:
    """真实权重 Qwen3-0.6B（float32 + flash + full-and-piecewise）：CLI 对齐校验。"""
    exit_code = main(
        [
            "verify",
            "speculative-decoding",
            "--model",
            DEFAULT_MODEL_ID,
            "--draft-model",
            DEFAULT_DRAFT_MODEL_ID,
            "--prompts",
            "用一句话解释 Speculative Decoding。",
            "只回答数字：37 乘以 19 等于多少？",
            "--draft-lengths",
            "1",
            "4",
            "--max-new-tokens",
            "8",
            "--token-budget",
            "64",
            "--block-size",
            "16",
            "--attention-backend",
            "flash",
            "--cudagraph-mode",
            "full-and-piecewise",
            "--dtype",
            "float32",
        ]
    )
    assert exit_code == 0


@pytest.mark.skipif(
    not _is_hf_model_cached(DEFAULT_TARGET_MODEL_ID),
    reason=f"本地未缓存 {DEFAULT_TARGET_MODEL_ID} 权重，跳过跨尺寸真权重测试",
)
def test_real_weight_qwen3_4b_and_0_6b_speculative_float16_parity() -> None:
    """真实跨尺寸权重 Qwen3-4B + Qwen3-0.6B（float16 + flash）端到端校验。"""
    exit_code = execute_compare_speculative_decoding(
        model=DEFAULT_TARGET_MODEL_ID,
        draft_model=DEFAULT_DRAFT_MODEL_ID,
        prompts=[
            "用一句话解释 Speculative Decoding。",
            "Explain greedy speculative decoding in one sentence.",
        ],
        draft_lengths=(4,),
        max_new_tokens=16,
        token_budget=64,
        block_size=16,
        attention_backend="flash",
        cudagraph_mode=CudaGraphMode.FULL_AND_PIECEWISE.value,
        dtype="float16",
    )
    assert exit_code == 0
