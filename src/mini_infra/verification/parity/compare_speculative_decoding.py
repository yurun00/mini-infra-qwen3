"""使用真实 Qwen3 权重比较 Greedy Speculative Decoding 与标准 ragged-batch 基线。

覆盖两类对齐：
1. 单请求逐 Prompt × 逐 draft_length 对照：验证贪心输出 100% 一致、首 Token Logits
   误差与接受率统计；
2. 多请求并发 ragged-batch 对照（启用 prefix caching + 错峰到达）：验证混批、回滚与
   共享前缀下输出 100% 一致。

入口：mini-infra verify speculative-decoding。
"""

from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any

import torch

from mini_infra.core import (
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    SpeculativeConfig,
    make_requests,
)
from mini_infra.engine import (
    BatchingMethod,
    EngineConfig,
    ScheduleResult,
    run_scheduler,
)
from mini_infra.model import (
    DEFAULT_DRAFT_MODEL_ID,
    DEFAULT_MODEL_ID,
    AttentionBackendKind,
    ModelConfig,
    parse_attention_backend_kind,
    resolve_model_directory,
)
from mini_infra.verification.numerics import first_token_logit_errors
from mini_infra.verification.parity._common import (
    build_environment,
    dump_json,
    prepare_cuda_model_config,
)
from mini_infra.worker import CudaGraphMode, WorkerResourcePool

DEFAULT_PROMPTS = [
    "用一句话解释 Speculative Decoding。",
    "Explain greedy speculative decoding and rejection sampling in two sentences.",
    "请列出 1 到 10 的平方数，用逗号分隔。",
    "只回答数字：37 乘以 19 等于多少？",
]


def _summarize_speculative_metrics(result: ScheduleResult) -> dict[str, Any]:
    sm = result.speculative_metrics
    assert sm is not None
    return {
        "num_speculative_tokens": sm.num_speculative_tokens,
        "num_request_verify_events": sm.num_request_verify_events,
        "num_proposed_tokens": sm.num_proposed_tokens,
        "num_accepted_tokens": sm.num_accepted_tokens,
        "acceptance_rate": sm.acceptance_rate,
        "mean_accepted_tokens_per_round": sm.mean_accepted_tokens_per_round,
        "mean_acceptance_length": sm.mean_acceptance_length,
        "num_accepted_tokens_per_pos": list(sm.num_accepted_tokens_per_pos),
        "num_proposed_tokens_per_pos": list(sm.num_proposed_tokens_per_pos),
        "acceptance_rate_per_pos": list(sm.acceptance_rate_per_pos),
        "num_draft_forward_steps": sm.num_draft_forward_steps,
        "num_target_verify_steps": sm.num_target_verify_steps,
        "draft_model_ms": sm.draft_model_ms,
        "draft_prepare_ms": sm.draft_prepare_ms,
        "draft_kv_cache_pool_bytes": sm.draft_kv_cache_pool_bytes,
    }


@torch.inference_mode()
def run_compare_speculative_decoding(
    model_config: ModelConfig,
    draft_model_config: ModelConfig,
    device: torch.device | str,
    sequences: Sequence[Sequence[int]],
    *,
    draft_lengths: Sequence[int] = (1, 4),
    max_new_tokens: int = 16,
    token_budget: int = 64,
    block_size: int = 16,
    max_running_requests: int = 4,
    attention_backend: AttentionBackendKind = "eager",
    cudagraph_mode: CudaGraphMode | str = CudaGraphMode.NONE,
    eos_token_id: int | None = None,
    stop_on_eos: bool = True,
    output: str | None = None,
    environment_metadata: dict[str, Any] | None = None,
    resource_pool: WorkerResourcePool | None = None,
) -> dict[str, Any]:
    """比较 Greedy Speculative Decoding 与标准 ragged-batch 基线的输出与 Logits 对齐。"""
    resolved_cg_mode = CudaGraphMode.from_str(cudagraph_mode)
    single_base_config = EngineConfig(
        PagedCacheConfig(block_size=block_size),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=1,
            batching_policy=RaggedBatchConfig(token_budget),
        ),
        attention_backend=attention_backend,
        cudagraph_mode=resolved_cg_mode,
    )

    single_cases: list[dict[str, Any]] = []
    max_logit_error = 0.0
    all_tokens_match = True

    pool_ctx = (
        nullcontext(resource_pool) if resource_pool is not None else WorkerResourcePool()
    )
    with pool_ctx as pool:
        for prompt_idx, seq in enumerate(sequences):
            single_req = make_requests([seq], [max_new_tokens])
            baseline = run_scheduler(
                single_base_config,
                model_config,
                device,
                single_req,
                eos_token_id=eos_token_id,
                stop_on_eos=stop_on_eos,
                should_capture_first_token_logits=True,
                resource_pool=pool,
            )
            baseline_tokens = baseline.sequences[0].token_ids

            for k in draft_lengths:
                spec_cfg = single_base_config.with_speculative_config(
                    SpeculativeConfig(
                        k,
                        model=draft_model_config.model,
                        revision=draft_model_config.revision,
                    )
                )
                spec_res = run_scheduler(
                    spec_cfg,
                    model_config,
                    device,
                    single_req,
                    eos_token_id=eos_token_id,
                    stop_on_eos=stop_on_eos,
                    should_capture_first_token_logits=True,
                    resource_pool=pool,
                )
                spec_tokens = spec_res.sequences[0].token_ids
                is_match = spec_tokens == baseline_tokens
                logit_err = max(first_token_logit_errors(baseline, spec_res).values())
                max_logit_error = max(max_logit_error, logit_err)
                all_tokens_match = all_tokens_match and is_match
                metrics = _summarize_speculative_metrics(spec_res)
                print(
                    "单请求 prompt=%d k=%d | 一致=%s | 首 Token 误差=%.6f | "
                    "接受率=%.1f%% | 平均接受长度=%.2f"
                    % (
                        prompt_idx,
                        k,
                        is_match,
                        logit_err,
                        metrics["acceptance_rate"] * 100.0,
                        metrics["mean_acceptance_length"],
                    )
                )
                single_cases.append(
                    {
                        "prompt_idx": prompt_idx,
                        "draft_length": k,
                        "tokens_match": is_match,
                        "first_token_logit_error": logit_err,
                        "baseline_token_ids": list(baseline_tokens),
                        "speculative_token_ids": list(spec_tokens),
                        "speculative_metrics": metrics,
                    }
                )

        # 多请求并发 ragged-batch（含 prefix caching + 错峰到达 + 变长预算）
        concurrent_k = max(draft_lengths)
        budgets = [
            min(3, max_new_tokens) if idx == len(sequences) - 1 else max_new_tokens
            for idx in range(len(sequences))
        ]
        arrivals = [0.0 if idx == 0 else 1.0 for idx in range(len(sequences))]
        concurrent_requests = make_requests(sequences, budgets, arrival_times_ms=arrivals)
        concurrent_base_config = EngineConfig(
            PagedCacheConfig(block_size=block_size, is_prefix_caching_enabled=True),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=min(max_running_requests, len(sequences)),
                batching_policy=RaggedBatchConfig(token_budget),
            ),
            attention_backend=attention_backend,
            cudagraph_mode=resolved_cg_mode,
        )
        concurrent_baseline = run_scheduler(
            concurrent_base_config,
            model_config,
            device,
            concurrent_requests,
            eos_token_id=eos_token_id,
            stop_on_eos=stop_on_eos,
            should_capture_first_token_logits=True,
            resource_pool=pool,
        )
        concurrent_spec = run_scheduler(
            concurrent_base_config.with_speculative_config(
                SpeculativeConfig(
                    concurrent_k,
                    model=draft_model_config.model,
                    revision=draft_model_config.revision,
                )
            ),
            model_config,
            device,
            concurrent_requests,
            eos_token_id=eos_token_id,
            stop_on_eos=stop_on_eos,
            should_capture_first_token_logits=True,
            resource_pool=pool,
        )
    concurrent_match = [s.token_ids for s in concurrent_spec.sequences] == [
        s.token_ids for s in concurrent_baseline.sequences
    ]
    concurrent_logit_errors = first_token_logit_errors(
        concurrent_baseline, concurrent_spec
    )
    concurrent_max_err = max(concurrent_logit_errors.values(), default=0.0)
    max_logit_error = max(max_logit_error, concurrent_max_err)
    all_tokens_match = all_tokens_match and concurrent_match
    concurrent_metrics = _summarize_speculative_metrics(concurrent_spec)
    print(
        "并发 ragged-batch (n=%d, k=%d) | 一致=%s | 首 Token 最大误差=%.6f | "
        "接受率=%.1f%% | 平均接受长度=%.2f"
        % (
            len(sequences),
            concurrent_k,
            concurrent_match,
            concurrent_max_err,
            concurrent_metrics["acceptance_rate"] * 100.0,
            concurrent_metrics["mean_acceptance_length"],
        )
    )

    result: dict[str, Any] = {
        "all_tokens_match": all_tokens_match,
        "max_first_token_logit_error": max_logit_error,
        "single_request_cases": single_cases,
        "concurrent_case": {
            "num_requests": len(sequences),
            "draft_length": concurrent_k,
            "tokens_match": concurrent_match,
            "max_first_token_logit_error": concurrent_max_err,
            "per_request_first_token_logit_error": concurrent_logit_errors,
            "speculative_metrics": concurrent_metrics,
        },
    }
    if output:
        dump_json(
            output,
            {"environment": environment_metadata or {}, "result": result},
        )
    return result


def execute_compare_speculative_decoding(
    model: str = DEFAULT_MODEL_ID,
    revision: str | None = None,
    draft_model: str = DEFAULT_DRAFT_MODEL_ID,
    draft_revision: str | None = None,
    prompts: Sequence[str] | None = None,
    draft_lengths: Sequence[int] = (1, 4),
    max_new_tokens: int = 16,
    token_budget: int = 64,
    block_size: int = 16,
    max_running_requests: int = 4,
    attention_backend: AttentionBackendKind = "eager",
    cudagraph_mode: str = CudaGraphMode.NONE.value,
    dtype: str = "float32",
    logits_atol: float | None = None,
    output: str | None = None,
) -> int:
    """运行真实权重 Greedy Speculative Decoding 对齐验证（返回 0 成功，1 失败）。"""
    if max_new_tokens < 2:
        raise ValueError("max_new_tokens 至少为 2")
    if max_running_requests < 1:
        raise ValueError("max_running_requests 必须大于 0")
    if token_budget < max_running_requests:
        raise ValueError("token_budget 不能小于 max_running_requests")
    if block_size < 1:
        raise ValueError("block_size 必须大于 0")
    if not draft_lengths or any(k < 1 for k in draft_lengths):
        raise ValueError("draft_lengths 不能为空且每项必须大于 0")
    resolved_backend = parse_attention_backend_kind(attention_backend)
    resolved_cg_mode = CudaGraphMode.from_str(cudagraph_mode)
    resolved_atol = (
        logits_atol if logits_atol is not None else (1e-4 if dtype == "float32" else 1.0)
    )
    if resolved_atol < 0:
        raise ValueError("logits_atol 不能为负数")

    device, _, tokenizer, model_config = prepare_cuda_model_config(model, revision, dtype)
    draft_directory = resolve_model_directory(draft_model, draft_revision)
    draft_model_config = ModelConfig(draft_directory, dtype=dtype)

    prompts_to_use = list(prompts) if prompts is not None else DEFAULT_PROMPTS
    sequences = [tokenizer.encode_chat_prompt(prompt) for prompt in prompts_to_use]

    environment = build_environment(
        device,
        model=model,
        revision=revision,
        draft_model=draft_model,
        draft_revision=draft_revision,
        dtype=dtype,
        draft_lengths=list(draft_lengths),
        max_new_tokens=max_new_tokens,
        token_budget=token_budget,
        block_size=block_size,
        max_running_requests=max_running_requests,
        attention_backend=resolved_backend,
        cudagraph_mode=resolved_cg_mode.value,
        logits_atol=resolved_atol,
        decoding="greedy",
        thinking=False,
    )

    result = run_compare_speculative_decoding(
        model_config,
        draft_model_config,
        device,
        sequences,
        draft_lengths=draft_lengths,
        max_new_tokens=max_new_tokens,
        token_budget=token_budget,
        block_size=block_size,
        max_running_requests=max_running_requests,
        attention_backend=resolved_backend,
        cudagraph_mode=resolved_cg_mode,
        eos_token_id=tokenizer.eos_token_id,
        stop_on_eos=True,
        output=output,
        environment_metadata=environment,
    )

    is_passed = (
        result["all_tokens_match"]
        and result["max_first_token_logit_error"] <= resolved_atol
        if dtype == "float32"
        else result["max_first_token_logit_error"] <= resolved_atol
    )
    if not is_passed:
        print(f"{dtype} Speculative Decoding 正确性检查失败")
        return 1
    return 0


__all__ = [
    "DEFAULT_PROMPTS",
    "execute_compare_speculative_decoding",
    "run_compare_speculative_decoding",
]
