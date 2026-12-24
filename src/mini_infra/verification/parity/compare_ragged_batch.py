"""使用真实 Qwen3 权重比较 chunked-prefill（P/D 相位互斥）与 ragged-batch（统一
Token-Budget 混批）
的输出一致性、首 Token Logits 误差与调度轨迹。

入口：mini-infra verify ragged-batch。
"""

from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any

import torch

from mini_infra.core import (
    ChunkedPrefillConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    make_requests,
)
from mini_infra.engine import (
    BatchingMethod,
    EngineConfig,
    ScheduleEvent,
    ScheduleResult,
    run_scheduler,
)
from mini_infra.model import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    ModelConfig,
)
from mini_infra.verification.numerics import first_token_logit_errors
from mini_infra.verification.parity._common import (
    build_environment,
    dump_json,
    prepare_cuda_model_config,
)
from mini_infra.worker import WorkerResourcePool

DEFAULT_PROMPTS = [
    "用一句话解释 Ragged Batch。",
    "请简要说明为什么把 Prefill chunk 与在途 Decode 放进同一步混批可以降低尾延迟。" * 8,
    "Explain continuous batching and ragged batching in one short sentence.",
    "只回答数字：23 乘以 19 等于多少？",
]
DEFAULT_BUDGETS = [8, 8, 8, 2]
DEFAULT_ARRIVALS = [0.0, 1.0, 1.0, 1.0]


def _compact_trace(events: Sequence[ScheduleEvent]) -> list[dict[str, Any]]:
    return [
        {
            "step_idx": step_idx,
            "phase": event.phase.value,
            "admitted_request_ids": list(event.admitted_request_ids),
            "finished_request_ids": list(event.finished_request_ids),
            "physical_batch_size": event.physical_batch_size,
            "num_scheduled_tokens": event.num_scheduled_tokens,
            "num_prefill_chunks": event.num_prefill_chunks,
            "num_prefill_tokens": event.num_prefill_tokens,
        }
        for step_idx, event in enumerate(events)
    ]


def _summarize_policy_metrics(run: ScheduleResult) -> dict[str, float | int]:
    sm = run.schedule_metrics
    bi = run.batch_info
    return {
        "makespan_ms": sm.makespan_ms,
        "busy_ms": sm.busy_ms,
        "scheduler_ms": sm.scheduler_ms,
        "queue_ms_p50": sm.queue_ms_p50,
        "queue_ms_p95": sm.queue_ms_p95,
        "prefill_ms_p50": sm.prefill_ms_p50,
        "prefill_ms_p95": sm.prefill_ms_p95,
        "ttft_ms_p50": sm.ttft_ms_p50,
        "ttft_ms_p95": sm.ttft_ms_p95,
        "itl_ms_p50": sm.itl_ms_p50,
        "itl_ms_p95": sm.itl_ms_p95,
        "itl_ms_max": sm.itl_ms_max,
        "padding_efficiency": bi.padding_efficiency if bi is not None else 0.0,
        "slot_utilization": bi.slot_utilization if bi is not None else 0.0,
        "num_prefill_steps": sm.num_prefill_steps,
        "num_decode_steps": sm.num_decode_steps,
        "num_mixed_steps": sm.num_mixed_steps,
        "max_consecutive_prefill_steps": sm.max_consecutive_prefill_steps,
        "num_oversize_prefill_steps": sm.num_oversize_prefill_steps,
        "num_prefill_chunks": sm.num_prefill_chunks,
        "max_prefill_step_tokens": sm.max_prefill_step_tokens,
        "max_prefill_step_ms": sm.max_prefill_step_ms,
    }


@torch.inference_mode()
def run_compare_ragged_batch(
    model_config: ModelConfig,
    device: torch.device | str,
    sequences: Sequence[Sequence[int]],
    budgets: Sequence[int],
    arrivals: Sequence[float] | None = None,
    eos_token_id: int | None = None,
    token_budget: int = 32,
    block_size: int = 16,
    max_running_requests: int = 4,
    output: str | None = None,
    environment_metadata: dict[str, Any] | None = None,
    *,
    resource_pool: WorkerResourcePool | None = None,
) -> dict[str, Any]:
    """比较 chunked-prefill 与 ragged-batch 的输出一致性、首 Token Logits 误差与调
    度轨迹。"""
    requests = make_requests(
        sequences,
        budgets,
        arrival_times_ms=arrivals
        if arrivals is not None
        else [0.0 if i == 0 else 1.0 for i in range(len(sequences))],
    )
    base_config = EngineConfig(
        PagedCacheConfig(block_size=block_size),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=max_running_requests,
            batching_policy=ChunkedPrefillConfig(token_budget),
        ),
    )

    pool_ctx = (
        nullcontext(resource_pool) if resource_pool is not None else WorkerResourcePool()
    )
    with pool_ctx as pool:
        chunked = run_scheduler(
            base_config,
            model_config,
            device,
            requests,
            eos_token_id=eos_token_id,
            stop_on_eos=False,
            should_capture_first_token_logits=True,
            resource_pool=pool,
        )
        ragged = run_scheduler(
            base_config.with_batching_policy(RaggedBatchConfig(token_budget)),
            model_config,
            device,
            requests,
            eos_token_id=eos_token_id,
            stop_on_eos=False,
            should_capture_first_token_logits=True,
            resource_pool=pool,
        )

    chunked_token_ids = [s.token_ids for s in chunked.sequences]
    ragged_token_ids = [s.token_ids for s in ragged.sequences]
    is_match = chunked_token_ids == ragged_token_ids
    logit_errors = first_token_logit_errors(chunked, ragged)
    max_logit_error = max(logit_errors.values())
    chunked_metrics = _summarize_policy_metrics(chunked)
    ragged_metrics = _summarize_policy_metrics(ragged)

    result: dict[str, Any] = {
        "tokens_match": is_match,
        "max_first_token_logit_error": max_logit_error,
        "per_request_first_token_logit_error": logit_errors,
        "prompt_token_lengths": [len(sequence) for sequence in sequences],
        "chunked_token_ids": chunked_token_ids,
        "ragged_token_ids": ragged_token_ids,
        "chunked_trace": _compact_trace(chunked.events),
        "ragged_trace": _compact_trace(ragged.events),
        "chunked_metrics": chunked_metrics,
        "ragged_metrics": ragged_metrics,
    }

    print("chunked-prefill 与 ragged-batch 逐请求 Token 一致:", is_match)
    print("首 Token Logits 最大误差: %.8f" % max_logit_error)
    print(
        "调度步数（P / D / M）: chunked-prefill=%d/%d/%d, ragged-batch=%d/%d/%d"
        % (
            chunked_metrics["num_prefill_steps"],
            chunked_metrics["num_decode_steps"],
            chunked_metrics["num_mixed_steps"],
            ragged_metrics["num_prefill_steps"],
            ragged_metrics["num_decode_steps"],
            ragged_metrics["num_mixed_steps"],
        )
    )
    print(
        "Padding 有效率: chunked-prefill=%.1f%%, ragged-batch=%.1f%%（chunk 总数: %d -> %d）"
        % (
            chunked_metrics["padding_efficiency"] * 100.0,
            ragged_metrics["padding_efficiency"] * 100.0,
            chunked_metrics["num_prefill_chunks"],
            ragged_metrics["num_prefill_chunks"],
        )
    )

    if output:
        dump_json(
            output,
            {"environment": environment_metadata or {}, "result": result},
        )

    return result


def execute_compare_ragged_batch(
    model: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_MODEL_REVISION,
    prompts: Sequence[str] | None = None,
    max_new_tokens: int = 8,
    token_budget: int = 32,
    block_size: int = 16,
    max_running_requests: int = 4,
    dtype: str = "float32",
    logits_atol: float = 1e-4,
    output: str | None = None,
) -> int:
    """运行 chunked-prefill 与 ragged-batch 对齐验证，返回退出码（0 成功，1 失败）。"""
    if max_new_tokens < 2:
        raise ValueError("max_new_tokens 至少为 2")
    if max_running_requests < 1:
        raise ValueError("max_running_requests 必须大于 0")
    if token_budget < max_running_requests:
        raise ValueError("token_budget 不能小于 max_running_requests")
    if block_size < 1:
        raise ValueError("block_size 必须大于 0")
    if logits_atol < 0:
        raise ValueError("logits_atol 不能为负数")

    device, _, tokenizer, model_config = prepare_cuda_model_config(model, revision, dtype)
    prompts_to_use = list(prompts) if prompts is not None else DEFAULT_PROMPTS
    sequences = [tokenizer.encode_chat_prompt(prompt) for prompt in prompts_to_use]
    if len(prompts_to_use) == len(DEFAULT_PROMPTS):
        budgets = [
            max_new_tokens,
            max_new_tokens,
            max_new_tokens,
            min(DEFAULT_BUDGETS[3], max_new_tokens),
        ]
        arrivals = list(DEFAULT_ARRIVALS)
    else:
        budgets = [
            2 if i == len(prompts_to_use) - 1 else max_new_tokens
            for i in range(len(prompts_to_use))
        ]
        arrivals = [0.0 if i == 0 else 1.0 for i in range(len(prompts_to_use))]

    environment = build_environment(
        device,
        model=model,
        revision=revision,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
        token_budget=token_budget,
        block_size=block_size,
        max_running_requests=max_running_requests,
        logits_atol=logits_atol,
        decoding="greedy, EOS disabled",
        thinking=False,
    )

    result = run_compare_ragged_batch(
        model_config=model_config,
        device=device,
        sequences=sequences,
        budgets=budgets,
        arrivals=arrivals,
        eos_token_id=tokenizer.eos_token_id,
        token_budget=token_budget,
        block_size=block_size,
        max_running_requests=max_running_requests,
        output=output,
        environment_metadata=environment,
    )

    if dtype == "float32" and (
        not result["tokens_match"] or result["max_first_token_logit_error"] > logits_atol
    ):
        print("float32 Ragged Batch 正确性检查失败")
        return 1
    return 0


__all__ = [
    "DEFAULT_ARRIVALS",
    "DEFAULT_BUDGETS",
    "DEFAULT_PROMPTS",
    "execute_compare_ragged_batch",
    "run_compare_ragged_batch",
]
