"""使用真实 Qwen3 权重验证 KV Cache Offloading 的端到端数值等价性。

覆盖三类核心场景（默认 float32 + Greedy + stop_on_eos=False + 全步 Logits 采集）：
1. L1 淘汰 -> CPU L2 跨请求命中（sync_load 快路径）：单并发下干扰请求挤出 GPU L1
   cached block，同前缀请求在空闲 GPU 上经 sync_load 恢复；
2. L1 淘汰 -> CPU L2 并发重叠命中（async_load 路径）：在途请求占用 running_queue 时，
   同前缀请求进入 WAITING_FOR_REMOTE_KVS 经 async_load 与计算硬件重叠；
3. 受限 physical block pool 抢占 recompute -> CPU L2 恢复：双请求并发在 Decode 阶段耗尽
   GPU 物理块触发 recompute 抢占并挤出被抢占请求的满块，重入时经 CPU L2 恢复。

入口：mini-infra verify offloading。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from mini_infra.config import (
    AttentionBackendKind,
    BatchingMethod,
    CudaGraphMode,
    EngineConfig,
    KVOffloadingConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    parse_attention_backend_kind,
)
from mini_infra.core import Request, make_requests, num_blocks_for_tokens
from mini_infra.engine import ScheduleResult, run_scheduler
from mini_infra.model import DEFAULT_MODEL_ID, ModelConfig
from mini_infra.verification.numerics import (
    all_step_logit_errors,
    are_tensors_finite,
    first_token_logit_errors,
    is_model_parity_passed,
    resolve_logits_atol,
)
from mini_infra.verification.parity._common import (
    build_environment,
    dump_json,
    prepare_cuda_model_config,
)
from mini_infra.worker import ensure_resource_pool

_SHARED_PREFIX = (
    "推理引擎的多级 KV Cache 架构将 GPU 显存作为 L1 热缓存，"
    "将页锁定主机内存作为 L2 温缓存，并以满块链式哈希作为全局寻址键。"
    * 5
    + "请结合上述背景简明作答：\n"
)
DEFAULT_SHARED_PROMPT_A = _SHARED_PREFIX + "概述 L2 缓存对长上下文多轮对话的主要收益。"
DEFAULT_SHARED_PROMPT_C = _SHARED_PREFIX + "说明只卸载不可变满块的设计考量。"
DEFAULT_FILLER_PROMPT = "只用一句话说明什么是连续批处理。"
_EVICTOR_SENTENCE = (
    "独立干扰请求用于占满紧凑的物理显存块，确保前序请求的 L1 前缀缓存被完整挤出。"
)
DEFAULT_EVICTOR_PROMPT = _EVICTOR_SENTENCE * 10 + "请用一句话总结该段内容。"
DEFAULT_PREEMPT_PROMPTS: tuple[str, str] = (
    "甲组并发测试上下文：动态调度器在显存紧张时会驱逐尾部请求并在空闲后恢复。" * 3
    + "请概括该机制。",
    "乙组并发测试上下文：主机侧页锁定内存可以在显存抢占后保留已完成的整块键值状态。" * 3
    + "请说明其作用。",
)


def _summarize_offloading_case(
    baseline: ScheduleResult,
    candidate: ScheduleResult,
) -> dict[str, Any]:
    """汇总单个对照场景的 Token 一致性、首步/全步 Logits 误差与 Offloading 旁路指标。"""
    base_tokens = [s.token_ids for s in baseline.sequences]
    cand_tokens = [s.token_ids for s in candidate.sequences]
    tokens_match = base_tokens == cand_tokens
    first_errors = first_token_logit_errors(baseline, candidate)
    all_errors = all_step_logit_errors(baseline, candidate)
    assert baseline.all_step_logits is not None and candidate.all_step_logits is not None
    is_finite = are_tensors_finite(baseline.all_step_logits) and are_tensors_finite(
        candidate.all_step_logits
    )
    om = candidate.offloading_metrics
    assert om is not None
    return {
        "tokens_match": tokens_match,
        "is_logits_finite": is_finite,
        "max_first_token_logit_error": max(first_errors.values(), default=0.0),
        "max_all_steps_logit_error": max(all_errors.values(), default=0.0),
        "per_request_first_token_logit_error": first_errors,
        "per_request_all_steps_logit_error": all_errors,
        "per_request_initial_prefix_cache_hit_tokens": [
            s.initial_prefix_cache_hit_tokens for s in candidate.sequences
        ],
        "per_request_initial_external_cache_hit_tokens": [
            s.initial_external_cache_hit_tokens for s in candidate.sequences
        ],
        "num_preemptions": candidate.schedule_metrics.num_preemptions,
        "offloading_metrics": om.to_dict(),
    }


def _check_case_passed(
    case_summary: dict[str, Any],
    *,
    dtype: str,
    logits_atol: float,
    extra_checks: Sequence[bool],
) -> bool:
    is_parity_ok = is_model_parity_passed(
        dtype=dtype,
        is_tokens_matched=case_summary["tokens_match"],
        max_first_token_logit_error=case_summary["max_first_token_logit_error"],
        max_all_steps_logit_error=case_summary["max_all_steps_logit_error"],
        is_logits_finite=case_summary["is_logits_finite"],
        logits_atol=logits_atol,
    )
    return is_parity_ok and all(extra_checks)


def _ensure_evictor_sequence(
    tokenizer: Any,
    *,
    min_blocks: int,
    block_size: int,
) -> list[int]:
    """按需扩展干扰 Prompt，确保其独占块数覆盖目标紧凑 physical block pool 容量。"""
    repeats = 10
    while True:
        prompt = _EVICTOR_SENTENCE * repeats + "请用一句话总结该段内容。"
        seq = tokenizer.encode_chat_prompt(prompt)
        if num_blocks_for_tokens(len(seq), block_size) >= min_blocks:
            return seq
        repeats += 6


@dataclass(frozen=True)
class _OffloadingScenarioSpec:
    """单个 Offloading 对照场景的声明式规格（驱动统一的基线 vs 候选执行闭环）。"""

    name: str
    requests: list[Request]
    max_running_requests: int
    token_budget: int
    baseline_num_blocks: int | None
    candidate_num_blocks: int


def _required_evictor_blocks(
    shared_seq_a: Sequence[int],
    shared_seq_c: Sequence[int],
    filler_seq: Sequence[int],
    *,
    max_new_tokens: int,
    block_size: int,
) -> int:
    """计算紧凑 GPU 池驱逐阈值：须同时容纳单并发 req_a 与双并发 filler + req_c。"""
    req_a_blocks = num_blocks_for_tokens(
        len(shared_seq_a) + max_new_tokens - 1, block_size
    )
    req_c_blocks = num_blocks_for_tokens(
        len(shared_seq_c) + max_new_tokens - 1, block_size
    )
    filler_blocks = num_blocks_for_tokens(
        len(filler_seq) + max(2, max_new_tokens) - 1, block_size
    )
    return max(req_a_blocks, filler_blocks + req_c_blocks)


def _run_offloading_scenario(
    spec: _OffloadingScenarioSpec,
    *,
    model_config: ModelConfig,
    device: torch.device | str,
    block_size: int,
    offload_cfg: KVOffloadingConfig,
    attention_backend: AttentionBackendKind,
    cudagraph_mode: CudaGraphMode,
    eos_token_id: int | None,
) -> dict[str, Any]:
    """按统一骨架执行单个场景的基线 vs Offloading 对照并返回汇总字典。"""
    base_cfg = EngineConfig(
        PagedCacheConfig(
            block_size=block_size,
            num_blocks=spec.baseline_num_blocks,
            is_prefix_caching_enabled=True,
        ),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=spec.max_running_requests,
            batching_policy=RaggedBatchConfig(spec.token_budget),
        ),
        attention_backend=attention_backend,
        cudagraph_mode=cudagraph_mode,
    )
    cand_cfg = replace(
        base_cfg,
        kv_cache_config=PagedCacheConfig(
            block_size=block_size,
            num_blocks=spec.candidate_num_blocks,
            is_prefix_caching_enabled=True,
        ),
        kv_offloading_config=offload_cfg,
    )
    baseline, candidate = (
        run_scheduler(
            cfg,
            model_config,
            device,
            spec.requests,
            eos_token_id=eos_token_id,
            stop_on_eos=False,
            logits_capture="all-steps",
        )
        for cfg in (base_cfg, cand_cfg)
    )
    return _summarize_offloading_case(baseline, candidate)


@torch.inference_mode()
def run_compare_offloading(
    model_config: ModelConfig,
    device: torch.device | str,
    *,
    shared_seq_a: Sequence[int],
    shared_seq_c: Sequence[int],
    evictor_seq: Sequence[int],
    filler_seq: Sequence[int],
    preempt_seqs: tuple[Sequence[int], Sequence[int]],
    max_new_tokens: int = 8,
    token_budget: int = 128,
    block_size: int = 16,
    num_cpu_blocks: int = 64,
    attention_backend: AttentionBackendKind = "eager",
    cudagraph_mode: CudaGraphMode | str = CudaGraphMode.NONE,
    eos_token_id: int | None = None,
    output: str | None = None,
    environment_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """运行三类端到端 KV Cache Offloading 对照场景并返回结构化结果。"""
    resolved_cg_mode = CudaGraphMode.from_str(cudagraph_mode)
    filler_budget = max(2, max_new_tokens)
    evictor_blocks = num_blocks_for_tokens(len(evictor_seq), block_size)
    required_evictor_blocks = _required_evictor_blocks(
        shared_seq_a,
        shared_seq_c,
        filler_seq,
        max_new_tokens=max_new_tokens,
        block_size=block_size,
    )
    if evictor_blocks < required_evictor_blocks:
        raise ValueError(
            f"evictor_seq 所需块数 ({evictor_blocks}) 小于驱逐阈值 {required_evictor_blocks}"
        )

    min_cpu_blocks = (len(shared_seq_a) + max_new_tokens - 1) // block_size + (
        len(evictor_seq) // block_size
    )
    if num_cpu_blocks < min_cpu_blocks:
        raise ValueError(
            f"num_cpu_blocks ({num_cpu_blocks}) 至少须达到 {min_cpu_blocks} "
            "以防干扰请求在 cpu offload pool 中提前淘汰目标前缀"
        )

    preempt_seq_0, preempt_seq_1 = preempt_seqs
    b0_init = num_blocks_for_tokens(len(preempt_seq_0), block_size)
    b1_init = num_blocks_for_tokens(len(preempt_seq_1), block_size)
    if b0_init < 2 or b1_init < 2:
        raise ValueError("抢占恢复场景的两条 Prompt 各自至少须覆盖 2 个物理块")
    first_cross_steps = b0_init * block_size - len(preempt_seq_0) + 1
    preempt_budget_0 = (b0_init + 1) * block_size - len(preempt_seq_0) + 2
    preempt_budget_1 = first_cross_steps + 2

    eviction_gpu_num_blocks = 1 + evictor_blocks
    offload_cfg = KVOffloadingConfig(num_cpu_blocks=num_cpu_blocks)
    scenario_specs = (
        # 场景 A1：L1 淘汰 -> CPU L2 跨请求命中（sync_load 快路径）
        _OffloadingScenarioSpec(
            name="l1_eviction_sync_load",
            requests=make_requests(
                [shared_seq_a, evictor_seq, shared_seq_c],
                [max_new_tokens, 1, max_new_tokens],
            ),
            max_running_requests=1,
            token_budget=token_budget,
            baseline_num_blocks=eviction_gpu_num_blocks,
            candidate_num_blocks=eviction_gpu_num_blocks,
        ),
        # 场景 A2：L1 淘汰 -> CPU L2 并发重叠命中（async_load 路径）
        _OffloadingScenarioSpec(
            name="l1_eviction_async_load",
            requests=make_requests(
                [shared_seq_a, evictor_seq, filler_seq, shared_seq_c],
                [max_new_tokens, 1, filler_budget, max_new_tokens],
            ),
            max_running_requests=2,
            token_budget=max(token_budget, 2),
            baseline_num_blocks=eviction_gpu_num_blocks,
            candidate_num_blocks=eviction_gpu_num_blocks,
        ),
        # 场景 B：受限 physical block pool 抢占 recompute -> CPU L2 恢复
        _OffloadingScenarioSpec(
            name="preemption_l2_recovery",
            requests=make_requests(
                [preempt_seq_0, preempt_seq_1],
                [preempt_budget_0, preempt_budget_1],
            ),
            max_running_requests=2,
            token_budget=max(token_budget, len(preempt_seq_0) + len(preempt_seq_1)),
            baseline_num_blocks=None,
            candidate_num_blocks=1 + b0_init + b1_init,
        ),
    )

    with ensure_resource_pool():
        scenarios = {
            spec.name: _run_offloading_scenario(
                spec,
                model_config=model_config,
                device=device,
                block_size=block_size,
                offload_cfg=offload_cfg,
                attention_backend=attention_backend,
                cudagraph_mode=resolved_cg_mode,
                eos_token_id=eos_token_id,
            )
            for spec in scenario_specs
        }
    all_tokens_match = all(s["tokens_match"] for s in scenarios.values())
    max_first_err = max(s["max_first_token_logit_error"] for s in scenarios.values())
    max_all_err = max(s["max_all_steps_logit_error"] for s in scenarios.values())

    for name, summary in scenarios.items():
        om = summary["offloading_metrics"]
        print(
            "场景 %s | Token 一致=%s | 首步误差=%.6f | 全步误差=%.6f | "
            "L2 命中=%d | sync/async/store=%d/%d/%d | loaded=%d | 重叠步=%d | "
            "抢占=%d | 后端=%s"
            % (
                name,
                summary["tokens_match"],
                summary["max_first_token_logit_error"],
                summary["max_all_steps_logit_error"],
                om["initial_offload_hit_tokens"],
                om["num_sync_load_jobs"],
                om["num_async_load_jobs"],
                om["num_async_store_jobs"],
                om["num_loaded_blocks"],
                om["num_overlapped_steps"],
                summary["num_preemptions"],
                om["transfer_backend"],
            )
        )

    result: dict[str, Any] = {
        "all_tokens_match": all_tokens_match,
        "max_first_token_logit_error": max_first_err,
        "max_all_steps_logit_error": max_all_err,
        "scenarios": scenarios,
    }
    if output:
        dump_json(
            output,
            {"environment": environment_metadata or {}, "result": result},
        )
    return result


def execute_compare_offloading(
    model: str = DEFAULT_MODEL_ID,
    revision: str | None = None,
    max_new_tokens: int = 8,
    token_budget: int = 128,
    block_size: int = 16,
    num_cpu_blocks: int = 64,
    attention_backend: AttentionBackendKind = "eager",
    cudagraph_mode: str = CudaGraphMode.NONE.value,
    dtype: str = "float32",
    logits_atol: float | None = None,
    output: str | None = None,
) -> int:
    """运行真实权重 KV Cache Offloading 端到端对齐验证（返回 0 成功，1 失败）。"""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens 必须大于 0")
    if token_budget < 2:
        raise ValueError("token_budget 至少为 2")
    if block_size < 1:
        raise ValueError("block_size 必须大于 0")
    if num_cpu_blocks < 1:
        raise ValueError("num_cpu_blocks 必须大于 0")
    resolved_backend = parse_attention_backend_kind(attention_backend)
    resolved_cg_mode = CudaGraphMode.from_str(cudagraph_mode)
    resolved_atol = resolve_logits_atol(dtype, logits_atol)

    device, _, tokenizer, model_config = prepare_cuda_model_config(model, revision, dtype)
    shared_seq_a = tokenizer.encode_chat_prompt(DEFAULT_SHARED_PROMPT_A)
    shared_seq_c = tokenizer.encode_chat_prompt(DEFAULT_SHARED_PROMPT_C)
    filler_seq = tokenizer.encode_chat_prompt(DEFAULT_FILLER_PROMPT)
    evictor_seq = _ensure_evictor_sequence(
        tokenizer,
        min_blocks=_required_evictor_blocks(
            shared_seq_a,
            shared_seq_c,
            filler_seq,
            max_new_tokens=max_new_tokens,
            block_size=block_size,
        ),
        block_size=block_size,
    )
    preempt_seqs = (
        tokenizer.encode_chat_prompt(DEFAULT_PREEMPT_PROMPTS[0]),
        tokenizer.encode_chat_prompt(DEFAULT_PREEMPT_PROMPTS[1]),
    )

    environment = build_environment(
        device,
        model=model,
        revision=revision,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
        token_budget=token_budget,
        block_size=block_size,
        num_cpu_blocks=num_cpu_blocks,
        attention_backend=resolved_backend,
        cudagraph_mode=resolved_cg_mode.value,
        logits_atol=resolved_atol,
        decoding="greedy, EOS disabled",
        thinking=False,
    )

    result = run_compare_offloading(
        model_config,
        device,
        shared_seq_a=shared_seq_a,
        shared_seq_c=shared_seq_c,
        evictor_seq=evictor_seq,
        filler_seq=filler_seq,
        preempt_seqs=preempt_seqs,
        max_new_tokens=max_new_tokens,
        token_budget=token_budget,
        block_size=block_size,
        num_cpu_blocks=num_cpu_blocks,
        attention_backend=resolved_backend,
        cudagraph_mode=resolved_cg_mode,
        eos_token_id=tokenizer.eos_token_id,
        output=output,
        environment_metadata=environment,
    )

    scenario_checks: tuple[
        tuple[str, Callable[[dict[str, Any], dict[str, Any]], Sequence[bool]]], ...
    ] = (
        (
            "l1_eviction_sync_load",
            lambda case, om: (
                om["initial_offload_hit_tokens"] > 0,
                case["per_request_initial_external_cache_hit_tokens"][2] > 0,
                om["num_sync_load_jobs"] >= 1,
                om["num_loaded_blocks"] >= 1,
            ),
        ),
        (
            "l1_eviction_async_load",
            lambda case, om: (
                om["initial_offload_hit_tokens"] > 0,
                case["per_request_initial_external_cache_hit_tokens"][3] > 0,
                om["num_async_load_jobs"] >= 1,
                om["num_overlapped_steps"] >= 1,
                om["num_loaded_blocks"] >= 1,
            ),
        ),
        (
            "preemption_l2_recovery",
            lambda case, om: (
                case["num_preemptions"] >= 1,
                om["num_stored_blocks"] >= 1,
                om["num_loaded_blocks"] >= 1,
            ),
        ),
    )
    for name, checks_fn in scenario_checks:
        case = result["scenarios"][name]
        if not _check_case_passed(
            case,
            dtype=dtype,
            logits_atol=resolved_atol,
            extra_checks=checks_fn(case, case["offloading_metrics"]),
        ):
            print(f"{dtype} KV Cache Offloading 正确性检查失败（场景: {name}）")
            return 1
    return 0


__all__ = [
    "DEFAULT_EVICTOR_PROMPT",
    "DEFAULT_FILLER_PROMPT",
    "DEFAULT_PREEMPT_PROMPTS",
    "DEFAULT_SHARED_PROMPT_A",
    "DEFAULT_SHARED_PROMPT_C",
    "execute_compare_offloading",
    "run_compare_offloading",
]
