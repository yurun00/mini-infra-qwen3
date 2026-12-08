"""使用真实 Qwen3 权重比较 eager 与 cuda-graph（整步 Decode CUDA Graph）的输出一致性。

入口：mini-infra verify cuda-graph。

对 eager / flash 两种 attention backend 与 prefill-first / ragged-batch 两种组批策略各运行一次 baseline
与 cuda-graph（同一负载、同一调度轨迹），要求逐请求 Greedy Token 100% 一致、首 Token Logits 误差 <= atol，
并统计走图的 uniform decode 步数（覆盖补齐伪序列、batch slot 退场复用与跨块追加）。
"""

from collections.abc import Sequence
from typing import Any

import torch

from mini_infra.core import (
    BatchingPolicy,
    PagedCacheConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulePhase,
    SchedulerConfig,
    make_requests,
)
from mini_infra.engine import (
    BatchingMethod,
    EngineConfig,
    estimate_capture_break_even_decode_steps,
    run_scheduler,
)
from mini_infra.model import (
    ATTENTION_BACKEND_KINDS,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
)
from mini_infra.verification.numerics import first_token_logit_errors
from mini_infra.verification.parity._common import (
    build_environment,
    dump_json,
    prepare_cuda_model,
)

DEFAULT_PROMPTS = [
    "用一句话解释 CUDA Graph。",
    "请简要说明为什么 Decode 阶段受 Kernel Launch 开销主导，而 Prefill 阶段受算力主导。"
    * 4,
    "Explain why padding a decode batch to a captured graph size is safe.",
    "只回答数字：17 乘以 23 等于多少？",
    "List three properties of a static memory address contract.",
]
# 预算参差不齐：请求陆续退场，触发 batch size 3 -> 补齐 4 等非 cudagraph batch size 的 padded decode。
DEFAULT_BUDGET_SCALES = [1.0, 0.75, 0.5, 0.25, 1.0]
DEFAULT_ARRIVALS = [0.0, 0.0, 1.0, 1.0, 2.0]


@torch.inference_mode()
def run_compare_cuda_graph(
    model: torch.nn.Module,
    sequences: Sequence[Sequence[int]],
    budgets: Sequence[int],
    arrivals: Sequence[float],
    eos_token_id: int | None = None,
    block_size: int = 16,
    max_running_requests: int = 4,
    token_budget: int = 64,
    logits_atol: float = 1e-4,
    output: str | None = None,
    environment_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """逐 (attention backend, batching policy) 组合比较 baseline 与 cuda-graph 的输出与首 Token Logits。"""
    requests = make_requests(sequences, budgets, arrival_times_ms=arrivals)
    policies: tuple[BatchingPolicy, ...] = (
        PrefillFirstConfig(),
        RaggedBatchConfig(token_budget),
    )
    cases: list[dict[str, Any]] = []
    for attention_backend in ATTENTION_BACKEND_KINDS:
        for policy in policies:
            base_config = EngineConfig(
                PagedCacheConfig(block_size=block_size),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(
                    max_running_requests=max_running_requests,
                    batching_policy=policy,
                ),
                attention_backend=attention_backend,
            )
            runs = [
                run_scheduler(
                    config,
                    model,
                    requests,
                    eos_token_id=eos_token_id,
                    stop_on_eos=False,
                    should_capture_first_token_logits=True,
                )
                for config in (base_config, base_config.with_cudagraph(True))
            ]
            baseline, cuda_graph = runs
            is_tokens_matched = [s.token_ids for s in baseline.sequences] == [
                s.token_ids for s in cuda_graph.sequences
            ]
            max_logit_error = max(
                first_token_logit_errors(baseline, cuda_graph).values(), default=0.0
            )
            decode_batch_sizes = sorted(
                {
                    event.physical_batch_size
                    for event in cuda_graph.events
                    if event.phase is SchedulePhase.DECODE
                }
            )
            capture_profile = cuda_graph.cudagraph_capture_profile
            baseline_decode_step_ms = (
                baseline.schedule_metrics.mean_decode_step_ms
                if baseline.schedule_metrics.num_decode_steps > 0
                else None
            )
            cuda_graph_decode_step_ms = (
                cuda_graph.schedule_metrics.mean_decode_step_ms
                if cuda_graph.schedule_metrics.num_decode_steps > 0
                else None
            )
            break_even_steps = (
                estimate_capture_break_even_decode_steps(
                    capture_profile.capture_ms,
                    baseline_decode_step_ms,
                    cuda_graph_decode_step_ms,
                )
                if (
                    capture_profile is not None
                    and baseline_decode_step_ms is not None
                    and cuda_graph_decode_step_ms is not None
                )
                else None
            )
            case = {
                "attention_backend": attention_backend,
                "batching_policy": str(policy),
                "tokens_match": is_tokens_matched,
                "max_first_token_logit_error": max_logit_error,
                "num_cudagraph_decode_steps": sum(
                    event.phase is SchedulePhase.DECODE for event in cuda_graph.events
                ),
                "decode_batch_sizes": decode_batch_sizes,
                "baseline_busy_ms": baseline.schedule_metrics.busy_ms,
                "cuda_graph_busy_ms": cuda_graph.schedule_metrics.busy_ms,
                "baseline_decode_step_ms": baseline_decode_step_ms,
                "cuda_graph_decode_step_ms": cuda_graph_decode_step_ms,
                "capture": (
                    capture_profile.to_dict() if capture_profile is not None else None
                ),
                "estimated_capture_break_even_decode_steps": break_even_steps,
            }
            cases.append(case)
            capture_summary = ""
            if capture_profile is not None:
                break_even_str = (
                    f", 摊销约 {break_even_steps:.1f} 步"
                    if break_even_steps is not None
                    else ""
                )
                capture_summary = (
                    f", capture={capture_profile.capture_ms:.1f} ms"
                    f" (+{capture_profile.capture_reserved_bytes / 1024**2:.1f} MiB res"
                    f"{break_even_str})"
                )
            print(
                "[%s | %s] Token 一致: %s, 首 Token Logits 最大误差: %.8f, 走图 Decode 步: %d (batch sizes=%s), "
                "busy_ms: %.1f -> %.1f%s"
                % (
                    attention_backend,
                    policy,
                    is_tokens_matched,
                    max_logit_error,
                    case["num_cudagraph_decode_steps"],
                    decode_batch_sizes,
                    case["baseline_busy_ms"],
                    case["cuda_graph_busy_ms"],
                    capture_summary,
                )
            )

    result = {
        "cases": cases,
        "tokens_match": all(case["tokens_match"] for case in cases),
        "max_first_token_logit_error": max(
            case["max_first_token_logit_error"] for case in cases
        ),
        "logits_atol": logits_atol,
    }
    if output:
        dump_json(output, {"environment": environment_metadata or {}, "result": result})
    return result


def execute_compare_cuda_graph(
    model: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_MODEL_REVISION,
    prompts: Sequence[str] | None = None,
    max_new_tokens: int = 32,
    block_size: int = 16,
    max_running_requests: int = 4,
    token_budget: int = 64,
    dtype: str = "float32",
    logits_atol: float = 1e-4,
    output: str | None = None,
) -> int:
    """运行 eager 与 cuda-graph 对齐验证，返回退出码（0 成功，1 失败）。"""
    if max_new_tokens < 2:
        raise ValueError("max_new_tokens 至少为 2（至少产生一步 Decode）")
    if max_running_requests < 1:
        raise ValueError("max_running_requests 必须大于 0")
    if token_budget < max_running_requests:
        raise ValueError("token_budget 不能小于 max_running_requests")
    if block_size < 1:
        raise ValueError("block_size 必须大于 0")
    if logits_atol < 0:
        raise ValueError("logits_atol 不能为负数")

    device, _, tokenizer, model_instance = prepare_cuda_model(model, revision, dtype)
    prompts_to_use = list(prompts) if prompts is not None else DEFAULT_PROMPTS
    sequences = [tokenizer.encode_chat_prompt(prompt) for prompt in prompts_to_use]
    if prompts is None:
        budgets = [max(2, int(max_new_tokens * scale)) for scale in DEFAULT_BUDGET_SCALES]
        arrivals = list(DEFAULT_ARRIVALS)
    else:
        budgets = [max_new_tokens] * len(prompts_to_use)
        arrivals = [0.0] * len(prompts_to_use)

    environment = build_environment(
        device,
        model=model,
        revision=revision,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
        block_size=block_size,
        max_running_requests=max_running_requests,
        token_budget=token_budget,
        logits_atol=logits_atol,
        decoding="greedy, EOS disabled",
        thinking=False,
    )
    result = run_compare_cuda_graph(
        model=model_instance,
        sequences=sequences,
        budgets=budgets,
        arrivals=arrivals,
        eos_token_id=tokenizer.eos_token_id,
        block_size=block_size,
        max_running_requests=max_running_requests,
        token_budget=token_budget,
        logits_atol=logits_atol,
        output=output,
        environment_metadata=environment,
    )

    if dtype == "float32" and (
        not result["tokens_match"] or result["max_first_token_logit_error"] > logits_atol
    ):
        print("float32 CUDA Graph 正确性检查失败")
        return 1
    return 0


__all__ = [
    "DEFAULT_ARRIVALS",
    "DEFAULT_BUDGET_SCALES",
    "DEFAULT_PROMPTS",
    "execute_compare_cuda_graph",
    "run_compare_cuda_graph",
]
