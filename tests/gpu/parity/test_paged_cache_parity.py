"""GPU 测试：验证 Dense 与 Paged KV Cache 的逐步 Logits 以及 Scheduler 调度输出完全对齐。

包含：
1. 单 Prompt 逐步 Logits 绝对误差与 Greedy Token 一致性测试（CLI + 直接调用）；
2. 调度器连续批处理环境下 Dense 与多 Block Size Paged KV Cache 输出一致性与入场轨迹测试（CLI + 直接调用）。

需要 GPU 和已下载的权重；不满足时自动跳过。
运行：pytest tests/gpu/parity/test_paged_cache_parity.py
"""

from __future__ import annotations

import pytest
import torch

from mini_infra.cli import main
from mini_infra.engine import Qwen3Tokenizer
from mini_infra.model import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    load_model,
    resolve_model_directory,
)
from mini_infra.verification.parity.compare_paged_cache_logits import (
    compare_paged_prompt,
)
from mini_infra.verification.parity.compare_paged_cache_scheduler import (
    DEFAULT_PROMPTS,
    run_compare_paged_cache_scheduler,
)

pytestmark = pytest.mark.gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU")
def test_compare_paged_cache_logits_cli() -> None:
    """通过 CLI 入口验证 mini-infra verify paged-cache-logits 的端到端执行。"""
    exit_code = main(
        [
            "verify",
            "paged-cache-logits",
            "--prompts",
            "用一句话解释 Paged KV Cache。",
            "--max-new-tokens",
            "4",
            "--block-size",
            "16",
            "--dtype",
            "float32",
        ]
    )
    assert exit_code == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU")
def test_compare_paged_cache_logits_direct() -> None:
    """直接调用核心对比函数，断言 float32 下逐 step 误差与 Token 完全一致。"""
    device = torch.device("cuda")
    model_dir = resolve_model_directory(DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION)
    tokenizer = Qwen3Tokenizer(model_dir)
    model = load_model(model_dir, device=device, dtype=torch.float32)
    model.eval()

    prompt = "Explain block tables in one short sentence."
    max_new_tokens = 6
    block_size = 4  # 选用较小 block_size 迫使产生跨块追加与索引

    res = compare_paged_prompt(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        block_size=block_size,
        device=device,
    )

    assert res["all_tokens_match"], f"Tokens divergence: {res['steps']}"
    assert res["max_abs_error"] <= 1e-4, f"Logits max error {res['max_abs_error']} > 1e-4"
    assert len(res["steps"]) == max_new_tokens - 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU")
def test_compare_paged_cache_scheduler_cli() -> None:
    """通过 CLI 入口验证 mini-infra verify paged-cache-scheduler 的端到端执行。"""
    exit_code = main(
        [
            "verify",
            "paged-cache-scheduler",
            "--max-new-tokens",
            "4",
            "--block-sizes",
            "4",
            "16",
            "--dtype",
            "float32",
        ]
    )
    assert exit_code == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU")
def test_compare_paged_cache_scheduler_direct() -> None:
    """直接调用调度器比对逻辑，断言 Dense 与 Paged 在多块大小下的逐请求输出 100% 一致。"""
    device = torch.device("cuda")
    model_dir = resolve_model_directory(DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION)
    tokenizer = Qwen3Tokenizer(model_dir)
    model = load_model(model_dir, device=device, dtype=torch.float32)
    model.eval()

    res = run_compare_paged_cache_scheduler(
        model=model,
        tokenizer=tokenizer,
        device=device,
        prompts=DEFAULT_PROMPTS,
        max_new_tokens=6,
        block_sizes=[4, 16],
        max_running_requests=2,
    )

    assert res["all_match_dense"], "Paged KV Cache 输出与 Dense 不一致"
    for bs in (4, 16):
        assert res["paged"][str(bs)]["matches_dense"]
        assert len(res["paged"][str(bs)]["admission_trace"]) > 0
        assert "block_reuse_count" in res["paged"][str(bs)]
        assert res["paged"][str(bs)]["block_reuse_count"] >= 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU")
@pytest.mark.parametrize("attention_backend", ["eager", "flash"])
def test_mixed_prefill_and_decode_execute_model_gpu_parity(
    attention_backend: str,
) -> None:
    """真实权重 CUDA float32：验证 PagedRunner.execute_model 在 eager/flash 下单步 P+D 混批与独立 Dense 等价。"""
    from mini_infra.core import KVCacheManager
    from mini_infra.model.attention import AttentionBackendKind
    from mini_infra.verification.smoke import dense_eager_forward
    from mini_infra.worker import PagedRunner, PagedSeqInput

    backend_kind: AttentionBackendKind = (
        "flash" if attention_backend == "flash" else "eager"
    )
    device = torch.device("cuda")
    model_dir = resolve_model_directory(DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION)
    tokenizer = Qwen3Tokenizer(model_dir)
    model = load_model(model_dir, device=device, dtype=torch.float32)
    model.eval()

    prompt_0 = tokenizer.encode_chat_prompt("用一句话解释 KV Cache。")
    prompt_1 = tokenizer.encode_chat_prompt(
        "Explain chunked prefill and decode piggybacking in two short sentences."
    )
    prompt_2 = tokenizer.encode_chat_prompt("Explain block tables in one sentence.")
    split_1 = len(prompt_1) // 2
    split_2 = len(prompt_2) // 2

    block_size = 16
    manager = KVCacheManager(block_size=block_size, num_blocks=64)
    runner = PagedRunner(model, block_size=block_size, attention_backend=backend_kind)
    runner.initialize_kv_cache(num_blocks=64)

    with torch.inference_mode():
        # 预热：req 0 整段 Prefill，req 2 前半 chunk
        assert manager.allocate_slots(0, len(prompt_0))
        assert manager.allocate_slots(2, split_2)
        warmup_out = runner.execute_model(
            [
                PagedSeqInput(prompt_0, 0, manager.block_table(0), should_sample=True),
                PagedSeqInput(
                    prompt_2[:split_2], 0, manager.block_table(2), should_sample=False
                ),
            ]
        )
        tok_0 = warmup_out.next_tokens[0]

        # 单步真混批：req 0 (Decode, q_len=1) + req 1 (中间 chunk, 不采样) + req 2 (尾 chunk, 采样)
        assert manager.allocate_slots(0, 1)
        assert manager.allocate_slots(1, split_1)
        assert manager.allocate_slots(2, len(prompt_2) - split_2)
        mixed_out = runner.execute_model(
            [
                PagedSeqInput(
                    (tok_0,), len(prompt_0), manager.block_table(0), should_sample=True
                ),
                PagedSeqInput(
                    prompt_1[:split_1], 0, manager.block_table(1), should_sample=False
                ),
                PagedSeqInput(
                    prompt_2[split_2:],
                    split_2,
                    manager.block_table(2),
                    should_sample=True,
                ),
            ],
            should_capture_logits=True,
        )
        assert mixed_out.captured_logits is not None
        assert len(mixed_out.next_tokens) == 2

        ref_0_logits, _ = dense_eager_forward(
            model,
            torch.tensor([prompt_0 + [tok_0]], dtype=torch.long, device=device),
        )
        ref_2_logits, _ = dense_eager_forward(
            model,
            torch.tensor([prompt_2], dtype=torch.long, device=device),
        )
        for sample_idx, ref_logits in enumerate(
            (ref_0_logits[0, -1].cpu(), ref_2_logits[0, -1].cpu())
        ):
            max_err = (mixed_out.captured_logits[sample_idx] - ref_logits).abs().max()
            assert max_err.item() <= 1e-4, (
                f"backend={backend_kind} sample={sample_idx} max_err={max_err.item()}"
            )
            assert mixed_out.next_tokens[sample_idx] == int(ref_logits.argmax())
