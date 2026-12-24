"""逐 Token 比较 Dense 与 Paged KV Cache 的 Logits 与生成一致性。"""

import math
from collections.abc import Sequence
from typing import Any

import torch

from mini_infra.core.block_manager import KVCacheManager
from mini_infra.engine import Qwen3Tokenizer
from mini_infra.model import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    ModelConfig,
)
from mini_infra.verification.numerics import resolve_logits_atol
from mini_infra.verification.parity._common import (
    build_environment,
    compare_logits,
    dump_json,
    prepare_cuda_model_config,
)
from mini_infra.verification.smoke import dense_eager_forward
from mini_infra.worker import (
    BlockTableUpdate,
    PagedRunner,
    SeqInput,
    ensure_resource_pool,
    open_resource_pool,
)

DEFAULT_PROMPTS = [
    "用一句话解释 Paged KV Cache。",
    "Explain block tables in one short sentence.",
]


@torch.inference_mode()
def compare_paged_prompt(
    model_config: ModelConfig,
    tokenizer: Qwen3Tokenizer,
    prompt: str,
    max_new_tokens: int,
    block_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """逐 Token 比较单个 prompt 在 Dense 与 Paged KV Cache 下的 Logits。"""
    token_ids = tokenizer.encode_chat_prompt(prompt)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)

    with ensure_resource_pool() as pool:
        model = pool.acquire_model(model_config, device)
        # 1. Prefill 阶段（得到第 1 个输出 token 以及初始 dense_cache）
        logits, dense_cache = dense_eager_forward(model, input_ids)
        next_token = int(torch.argmax(logits[0, -1]).item())
        generated = [next_token]

        # 2. 初始化 Paged 物理池与管理器
        max_length = len(token_ids) + max_new_tokens - 1
        blocks_needed = math.ceil(max_length / block_size)
        num_blocks = blocks_needed + 1  # 包含 null block 0

        manager = KVCacheManager(block_size=block_size, num_blocks=num_blocks)
        prefill_blocks = manager.allocate_slots(0, num_new_tokens=len(token_ids))
        if prefill_blocks is None:
            raise RuntimeError("分配 Prefill 物理块失败")

        runner = PagedRunner(model_config, device, block_size)
        try:
            runner.initialize_input_batch(
                max_blocks_per_req=blocks_needed,
                max_num_reqs=1,
                max_num_tokens=len(token_ids),
            )
            runner.initialize_kv_cache(num_blocks)
            prefill_out = runner.execute_model(
                [SeqInput(0, token_ids, 0)],
                block_table_update=BlockTableUpdate(
                    new_blocks_by_batch_slot=[(0, prefill_blocks)]
                ),
                should_capture_logits=True,
            )
            assert prefill_out.captured_logits is not None

            prefill_cmp = compare_logits(
                logits[0, -1].cpu(),
                prefill_out.captured_logits[0],
                step=0,
                reference_name="dense",
                candidate_name="paged",
                extra="phase=prefill",
            )
            steps: list[dict[str, Any]] = []

            # 3. 逐步 Decode 比较
            for step in range(max_new_tokens - 1):
                position = len(token_ids) + step
                # Paged 分配本步新 slot，allocate_slots 返回本次新增物理块（未跨块为 ()）
                delta_blocks = manager.allocate_slots(0, num_new_tokens=1)
                if delta_blocks is None:
                    raise RuntimeError(f"步骤 {step + 1} 分配 Decode 物理块失败")

                decode_out = runner.execute_model(
                    [SeqInput(0, (next_token,), position)],
                    block_table_update=(
                        BlockTableUpdate(new_blocks_by_batch_slot=[(0, delta_blocks)])
                        if delta_blocks
                        else None
                    ),
                    should_capture_logits=True,
                )
                assert decode_out.captured_logits is not None

                # Dense Decode（单请求无 Padding，直接传 past_key_values）
                dense_input = torch.tensor(
                    [[next_token]], dtype=torch.long, device=device
                )
                dense_pos = torch.tensor([[position]], dtype=torch.long, device=device)
                dense_logits, dense_cache = dense_eager_forward(
                    model,
                    dense_input,
                    position_ids=dense_pos,
                    past_key_values=dense_cache,
                )

                dense_last = dense_logits[0, -1].cpu()
                paged_last = decode_out.captured_logits[0]

                comparison = compare_logits(
                    dense_last,
                    paged_last,
                    step=step + 1,
                    reference_name="dense",
                    candidate_name="paged",
                    extra=f"position={position}",
                )

                steps.append(
                    {
                        "step": step + 1,
                        "position": position,
                        "max_abs_error": comparison.max_abs_error,
                        "mean_abs_error": comparison.mean_abs_error,
                        "dense_token_id": comparison.reference_token,
                        "paged_token_id": comparison.candidate_token,
                        "token_match": comparison.matches,
                    }
                )

                next_token = comparison.reference_token
                generated.append(next_token)
        finally:
            runner.close()

    return {
        "prompt": prompt,
        "prompt_tokens": len(token_ids),
        "generated_token_ids": generated,
        "all_tokens_match": prefill_cmp.matches
        and all(item["token_match"] for item in steps),
        "max_abs_error": max(
            prefill_cmp.max_abs_error,
            *(item["max_abs_error"] for item in steps),
        ),
        "steps": steps,
    }


def execute_compare_paged_logits(
    model: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_MODEL_REVISION,
    prompts: Sequence[str] | None = None,
    max_new_tokens: int = 8,
    block_size: int = 16,
    dtype: str = "float32",
    logits_atol: float | None = None,
    output: str | None = None,
) -> int:
    """运行 Paged KV Cache Logits 对齐检查，返回退出码（0 成功，1 失败）。"""
    if max_new_tokens < 2:
        raise ValueError("max_new_tokens 至少为 2")
    if block_size < 1:
        raise ValueError("block_size 必须为正")

    resolved_atol = resolve_logits_atol(dtype, logits_atol)

    device, _, tokenizer, model_config = prepare_cuda_model_config(model, revision, dtype)
    prompts_to_run = list(prompts) if prompts else DEFAULT_PROMPTS

    print(
        f"=== 开始 Paged KV Cache Logits 对照 (dtype={dtype}, atol={resolved_atol}, block_size={block_size}) ==="
    )
    with open_resource_pool():
        results = [
            compare_paged_prompt(
                model_config,
                tokenizer,
                prompt,
                max_new_tokens=max_new_tokens,
                block_size=block_size,
                device=device,
            )
            for prompt in prompts_to_run
        ]

    all_tokens_match = all(r["all_tokens_match"] for r in results)
    overall_max_error = max(r["max_abs_error"] for r in results) if results else 0.0
    passed = all_tokens_match and overall_max_error <= resolved_atol

    print("\n逐 Token Top-1 一致:", all_tokens_match)
    print(f"最大 Logits 绝对误差: {overall_max_error:.6f}")
    print(f"阈值检查: passed={passed}, atol={resolved_atol}")

    if output:
        environment = build_environment(
            device,
            model=model,
            revision=revision,
            dtype=dtype,
            block_size=block_size,
            max_new_tokens=max_new_tokens,
            logits_atol=resolved_atol,
        )
        payload = {
            "environment": environment,
            "passed": passed,
            "results": results,
        }
        dump_json(output, payload)

    return 0 if passed else 1


__all__ = [
    "compare_paged_prompt",
    "execute_compare_paged_logits",
]
