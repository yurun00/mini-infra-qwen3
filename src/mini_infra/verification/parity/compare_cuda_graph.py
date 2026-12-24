"""使用真实 Qwen3 权重比较关闭与开启各 CUDA Graph 模式的数值与行为等价性。

入口：mini-infra verify cuda-graph（真实权重默认针对生产路径 flash attention backend；
eager attention backend 的图捕获兼容性由 tests/gpu/parity/test_cuda_graph_parity.py 覆
盖）。

覆盖全部三种启用模式（full-decode / piecewise / full-and-piecewise），每模式执行两项正交
检查：
1. Runner 级逐步校验（PairwisePagedRunner）：所有模式共享同一套 4 阶段剧本（Prefill →
   多步 3 -> 4 padded decode → 退场复用 MIXED → Decode），校验每步 Greedy Token、逐步
   Logits（Prefill / MIXED / Decode）、整池逐层落盘 K/V、数值有限性及
   physical block pool / 非活跃 batch slot 隔离；
2. ragged-batch 动态调度校验（run_scheduler）：以错峰到达、退场复用与 MIXED <-> DECODE
   交替运行一次完整调度，验证 EngineCore 接线、多桶切换与端到端 Greedy Token 一致性。
"""

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any, NamedTuple

import torch

from mini_infra.core import (
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulePhase,
    SchedulerConfig,
    make_requests,
    num_blocks_for_tokens,
)
from mini_infra.engine import BatchingMethod, EngineConfig, run_scheduler
from mini_infra.model import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    AttentionBackendKind,
    ModelConfig,
)
from mini_infra.verification.numerics import first_token_logit_errors
from mini_infra.verification.parity._common import (
    build_environment,
    dump_json,
    prepare_cuda_model_config,
)
from mini_infra.verification.parity._pairwise_paged_runner import PairwisePagedRunner
from mini_infra.worker import (
    CudaGraphMode,
    WorkerResourcePool,
    compute_cudagraph_batch_sizes,
)

DEFAULT_PROMPTS = [
    "用一句话解释 CUDA Graph。",
    "请简要说明为什么 Decode 阶段受 Kernel Launch 开销主导，而 Prefill 阶段受算力主导。"
    * 4,
    "Explain why padding a decode batch to a captured graph size is safe.",
    "只回答数字：17 乘以 23 等于多少？",
    "List three properties of a static memory address contract.",
]
# 预算参差不齐：请求陆续退场，触发 3 -> 4 等非 cudagraph batch size 的 padded decode。
DEFAULT_BUDGET_SCALES = [1.0, 0.75, 0.5, 0.25, 1.0]
DEFAULT_ARRIVALS = [0.0, 0.0, 1.0, 1.0, 2.0]
_ACTIVE_CUDAGRAPH_MODES: tuple[CudaGraphMode, ...] = (
    CudaGraphMode.FULL_DECODE,
    CudaGraphMode.PIECEWISE,
    CudaGraphMode.FULL_AND_PIECEWISE,
)


class PaddedDecodePlan(NamedTuple):
    """Runner 级 padded decode 校验的真实并发数与重放目标 cudagraph batch size。"""

    active_batch_size: int
    padded_batch_size: int


@dataclass(frozen=True)
class RunnerParityCase:
    """单个 attention backend × cudagraph_mode 的 Runner 级逐步 Logits、整池 K/V 与
    隔离检验结果。"""

    attention_backend: AttentionBackendKind
    cudagraph_mode: str
    active_batch_size: int
    padded_batch_size: int
    num_decode_steps: int
    is_tokens_matched: bool
    is_finite: bool
    max_step_logit_error: float
    max_decode_logit_error: float
    max_kv_error: float
    max_kv_rel_error: float
    is_pool_isolated: bool
    is_padding_rows_trimmed: bool
    is_inactive_batch_slots_isolated: bool
    step_max_logit_errors: tuple[float, ...]

    def is_passed(self, dtype: str, logits_atol: float) -> bool:
        if not (
            self.is_finite
            and self.is_pool_isolated
            and self.is_padding_rows_trimmed
            and self.is_inactive_batch_slots_isolated
        ):
            return False
        if dtype != "float32":
            return True
        return (
            self.is_tokens_matched
            and self.max_step_logit_error <= logits_atol
            and self.max_kv_rel_error <= logits_atol
        )

    def format_summary(self) -> str:
        return (
            "[%s | %s | runner %d->%d, %d步decode] Token 一致: %s, Logits 最大误差: %.8f "
            "(decode: %.8f), KV 最大误差: %.8f (rel: %.8f), physical block pool 隔离: %s, "
            "padding row 截断: %s, 非活跃 batch slot 隔离: %s"
            % (
                self.attention_backend,
                self.cudagraph_mode,
                self.active_batch_size,
                self.padded_batch_size,
                self.num_decode_steps,
                self.is_tokens_matched,
                self.max_step_logit_error,
                self.max_decode_logit_error,
                self.max_kv_error,
                self.max_kv_rel_error,
                self.is_pool_isolated,
                self.is_padding_rows_trimmed,
                self.is_inactive_batch_slots_isolated,
            )
        )


@dataclass(frozen=True)
class _RunnerParityScenario:
    """Runner 级全模式共享的统一执行剧本与静态池容量规格（与 cudagraph_mode 无关）。"""

    active_sequences: tuple[list[int], ...]
    mixed_sequence: list[int] | None
    padded_batch_size: int
    num_decode_steps: int
    max_blocks_per_req: int
    num_blocks: int
    max_num_tokens: int


@dataclass(frozen=True)
class SchedulerParityCase:
    """run_scheduler 端到端动态调度下关闭 vs 开启指定 cudagraph_mode 的一致性检验结果。"""

    attention_backend: AttentionBackendKind
    batching_policy: str
    is_tokens_matched: bool
    max_first_token_logit_error: float
    num_cudagraph_decode_steps: int
    decode_batch_sizes: tuple[int, ...]
    cudagraph_mode: str = CudaGraphMode.FULL_DECODE.value
    num_mixed_steps: int = 0

    def is_passed(self, dtype: str, logits_atol: float) -> bool:
        return dtype != "float32" or (
            self.is_tokens_matched and self.max_first_token_logit_error <= logits_atol
        )

    def format_summary(self) -> str:
        return (
            "[%s | %s | scheduler %s] Token 一致: %s, 首 Token Logits 最大误差: %.8f, "
            "Decode 步: %d (batch sizes=%s), Mixed 步: %d"
            % (
                self.attention_backend,
                self.cudagraph_mode,
                self.batching_policy,
                self.is_tokens_matched,
                self.max_first_token_logit_error,
                self.num_cudagraph_decode_steps,
                list(self.decode_batch_sizes),
                self.num_mixed_steps,
            )
        )


def _select_padded_decode_batch_sizes(
    num_sequences: int, max_running_requests: int
) -> PaddedDecodePlan:
    """为 Runner 级 padded decode 校验选取 PaddedDecodePlan(active_batch_size,
    padded_batch_size)。

    若活跃请求数恰好命中某个 cudagraph batch size（例如 max_running_requests=4 时取 4），
    重放不会补入伪序列，也就测不到伪序列与闲置 batch slot / null block 的隔离性。
    因此从可用并发上限 max_active 向下挑出最大的、不在 cudagraph batch size 中的数
    （例如 (1, 2, 4) 下选 3 -> 补齐到 4）；仅当 1..max_active 全部都是 cudagraph batch
    size
    （如 max_active <= 2）无法触发 padding 时，退回取 max_active。
    """
    cudagraph_batch_sizes = compute_cudagraph_batch_sizes(max_running_requests)
    cudagraph_size_set = set(cudagraph_batch_sizes)
    max_active = min(num_sequences, max_running_requests, cudagraph_batch_sizes[-1])
    # 故意避开已录制的 cudagraph batch size，强制每步 Decode 触发 padded decode；找不到再
    # 兜底取 max_active。
    active_batch_size = next(
        (n for n in range(max_active, 0, -1) if n not in cudagraph_size_set),
        max_active,
    )
    padded_batch_size = next(
        size for size in cudagraph_batch_sizes if size >= active_batch_size
    )
    return PaddedDecodePlan(
        active_batch_size=active_batch_size,
        padded_batch_size=padded_batch_size,
    )


def _build_runner_parity_scenario(
    sequences: Sequence[Sequence[int]],
    budgets: Sequence[int],
    *,
    block_size: int,
    max_running_requests: int,
) -> _RunnerParityScenario:
    """构造全模式共享的 4 阶段 Runner 剧本：
    Prefill → 多步 Decode → 退场复用 MIXED → Decode。"""
    plan = _select_padded_decode_batch_sizes(len(sequences), max_running_requests)
    # 输出预算包含 Prefill 产出的首 Token，扣除 1 后为后续 Decode 步数。
    num_decode_steps = max(1, min(budgets[: plan.active_batch_size]) - 1)
    active_sequences = tuple(list(seq) for seq in sequences[: plan.active_batch_size])
    mixed_sequence = (
        list(sequences[plan.active_batch_size])
        if plan.active_batch_size >= 2 and len(sequences) > plan.active_batch_size
        else None
    )
    extra_decode_after_mixed = 1 if mixed_sequence is not None else 0
    active_final_lens = [
        len(seq) + num_decode_steps + extra_decode_after_mixed for seq in active_sequences
    ]
    all_final_lens = (
        [*active_final_lens, len(mixed_sequence) + 1]
        if mixed_sequence is not None
        else active_final_lens
    )
    max_blocks_per_req = max(num_blocks_for_tokens(n, block_size) for n in all_final_lens)

    blocks_before_replace = sum(
        num_blocks_for_tokens(n, block_size) for n in active_final_lens
    )
    blocks_after_replace = (
        sum(num_blocks_for_tokens(n, block_size) for n in active_final_lens[1:])
        + num_blocks_for_tokens(len(mixed_sequence) + 1, block_size)
        if mixed_sequence is not None
        else 0
    )
    # block 0 保留为 null block，再额外留 1 个永不分配的哨兵物理块校验越界污染。
    num_blocks = 1 + max(blocks_before_replace, blocks_after_replace) + 1
    mixed_step_tokens = (
        plan.active_batch_size - 1 + len(mixed_sequence)
        if mixed_sequence is not None
        else 0
    )
    max_num_tokens = max(
        max_running_requests,
        sum(len(seq) for seq in active_sequences),
        mixed_step_tokens,
    )
    return _RunnerParityScenario(
        active_sequences=active_sequences,
        mixed_sequence=mixed_sequence,
        padded_batch_size=plan.padded_batch_size,
        num_decode_steps=num_decode_steps,
        max_blocks_per_req=max_blocks_per_req,
        num_blocks=num_blocks,
        max_num_tokens=max_num_tokens,
    )


@torch.inference_mode()
def _compare_runner_stepwise_cudagraph_modes(
    model: torch.nn.Module,
    scenario: _RunnerParityScenario,
    *,
    block_size: int = 16,
    max_running_requests: int = 4,
    attention_backend: AttentionBackendKind = "flash",
    cudagraph_modes: Sequence[CudaGraphMode] = _ACTIVE_CUDAGRAPH_MODES,
) -> list[RunnerParityCase]:
    """在统一 Runner 剧本下逐模式对照关闭与开启 CUDA Graph 的逐步 Logits、整池 K/V
    与隔离性。"""
    active_batch_size = len(scenario.active_sequences)
    active_batch_slots = list(range(active_batch_size))
    cases: list[RunnerParityCase] = []
    for mode in cudagraph_modes:
        pairwise_runner = PairwisePagedRunner(
            model,
            block_size=block_size,
            num_blocks=scenario.num_blocks,
            max_blocks_per_req=scenario.max_blocks_per_req,
            max_num_reqs=max_running_requests,
            max_num_tokens=scenario.max_num_tokens,
            attention_backend=attention_backend,
            cudagraph_mode=mode,
        )
        pairwise_runner.capture()
        pairwise_runner.prefill(dict(enumerate(scenario.active_sequences)))
        for _ in range(scenario.num_decode_steps):
            pairwise_runner.decode(active_batch_slots)
        if scenario.mixed_sequence is not None:
            # 退场 slot 0 并同一步装入新 Prompt 与其余活跃 Decode 混批（闲置 slot 不触碰）
            pairwise_runner.step(
                prompts_by_batch_slot={0: scenario.mixed_sequence},
                decode_batch_slots=active_batch_slots[1:],
                retired_batch_slots=(0,),
            )
            pairwise_runner.decode(active_batch_slots)

        report = pairwise_runner.check_kv_and_isolation()
        case = RunnerParityCase(
            attention_backend=attention_backend,
            cudagraph_mode=mode.value,
            active_batch_size=active_batch_size,
            padded_batch_size=scenario.padded_batch_size,
            num_decode_steps=len(pairwise_runner.decode_step_logit_errors),
            is_tokens_matched=pairwise_runner.is_tokens_matched,
            is_finite=pairwise_runner.is_logits_finite and report.is_kv_finite,
            max_step_logit_error=max(pairwise_runner.step_logit_errors, default=0.0),
            max_decode_logit_error=max(
                pairwise_runner.decode_step_logit_errors, default=0.0
            ),
            max_kv_error=report.max_kv_error,
            max_kv_rel_error=report.max_kv_rel_error,
            is_pool_isolated=report.is_pool_isolated,
            is_padding_rows_trimmed=report.is_padding_rows_trimmed,
            is_inactive_batch_slots_isolated=report.is_inactive_batch_slots_isolated,
            step_max_logit_errors=tuple(pairwise_runner.step_logit_errors),
        )
        print(case.format_summary())
        cases.append(case)
    return cases


@torch.inference_mode()
def _compare_ragged_schedule_cudagraph_modes(
    model_config: ModelConfig,
    device: torch.device | str,
    sequences: Sequence[Sequence[int]],
    budgets: Sequence[int],
    arrivals: Sequence[float],
    *,
    eos_token_id: int | None,
    block_size: int,
    max_running_requests: int,
    token_budget: int,
    attention_backend: AttentionBackendKind = "flash",
    cudagraph_modes: Sequence[CudaGraphMode] = _ACTIVE_CUDAGRAPH_MODES,
    resource_pool: WorkerResourcePool | None = None,
) -> list[SchedulerParityCase]:
    """在 ragged-batch 动态调度下共享一次 baseline，对照全部启用模式的端到端一致性。"""
    policy = RaggedBatchConfig(token_budget)
    requests = make_requests(sequences, budgets, arrival_times_ms=arrivals)
    base_config = EngineConfig(
        PagedCacheConfig(block_size=block_size),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=max_running_requests,
            batching_policy=policy,
        ),
        attention_backend=attention_backend,
    )
    baseline = run_scheduler(
        base_config,
        model_config,
        device,
        requests,
        eos_token_id=eos_token_id,
        stop_on_eos=False,
        should_capture_first_token_logits=True,
        resource_pool=resource_pool,
    )
    cases: list[SchedulerParityCase] = []
    for mode in cudagraph_modes:
        cuda_graph = run_scheduler(
            base_config.with_cudagraph_mode(mode),
            model_config,
            device,
            requests,
            eos_token_id=eos_token_id,
            stop_on_eos=False,
            should_capture_first_token_logits=True,
            resource_pool=resource_pool,
        )
        decode_events = [e for e in cuda_graph.events if e.phase is SchedulePhase.DECODE]
        mixed_events = [e for e in cuda_graph.events if e.phase is SchedulePhase.MIXED]
        case = SchedulerParityCase(
            attention_backend=attention_backend,
            batching_policy=str(policy),
            is_tokens_matched=[s.token_ids for s in baseline.sequences]
            == [s.token_ids for s in cuda_graph.sequences],
            max_first_token_logit_error=max(
                first_token_logit_errors(baseline, cuda_graph).values(), default=0.0
            ),
            num_cudagraph_decode_steps=len(decode_events),
            decode_batch_sizes=tuple(
                sorted({e.physical_batch_size for e in decode_events})
            ),
            cudagraph_mode=mode.value,
            num_mixed_steps=len(mixed_events),
        )
        print(case.format_summary())
        cases.append(case)
    return cases


@torch.inference_mode()
def run_compare_cuda_graph(
    model_config: ModelConfig,
    device: torch.device | str,
    sequences: Sequence[Sequence[int]],
    budgets: Sequence[int],
    arrivals: Sequence[float],
    eos_token_id: int | None = None,
    block_size: int = 16,
    max_running_requests: int = 4,
    token_budget: int = 64,
    attention_backend: AttentionBackendKind = "flash",
    logits_atol: float = 1e-4,
    output: str | None = None,
    environment_metadata: dict[str, Any] | None = None,
    cudagraph_modes: Sequence[CudaGraphMode] = _ACTIVE_CUDAGRAPH_MODES,
    *,
    resource_pool: WorkerResourcePool | None = None,
) -> dict[str, Any]:
    """运行全模式 Runner 级逐步校验与 ragged-batch 动态调度 CUDA Graph 对齐检查。"""
    scenario = _build_runner_parity_scenario(
        sequences,
        budgets,
        block_size=block_size,
        max_running_requests=max_running_requests,
    )
    pool_ctx = (
        nullcontext(resource_pool) if resource_pool is not None else WorkerResourcePool()
    )
    with pool_ctx as pool:
        model = pool.acquire_model(model_config, device)
        runner_cases = _compare_runner_stepwise_cudagraph_modes(
            model,
            scenario,
            block_size=block_size,
            max_running_requests=max_running_requests,
            attention_backend=attention_backend,
            cudagraph_modes=cudagraph_modes,
        )
        scheduler_cases = _compare_ragged_schedule_cudagraph_modes(
            model_config,
            device,
            sequences,
            budgets,
            arrivals,
            eos_token_id=eos_token_id,
            block_size=block_size,
            max_running_requests=max_running_requests,
            token_budget=token_budget,
            attention_backend=attention_backend,
            cudagraph_modes=cudagraph_modes,
            resource_pool=pool,
        )
    all_cases: tuple[RunnerParityCase | SchedulerParityCase, ...] = (
        *runner_cases,
        *scheduler_cases,
    )
    result: dict[str, Any] = {
        "runner_cases": [asdict(c) for c in runner_cases],
        "scheduler_cases": [asdict(c) for c in scheduler_cases],
        "tokens_match": all(c.is_tokens_matched for c in all_cases),
        "max_step_logit_error": max(
            (c.max_step_logit_error for c in runner_cases), default=0.0
        ),
        "max_decode_logit_error": max(
            (c.max_decode_logit_error for c in runner_cases), default=0.0
        ),
        "max_kv_error": max((c.max_kv_error for c in runner_cases), default=0.0),
        "max_kv_rel_error": max((c.max_kv_rel_error for c in runner_cases), default=0.0),
        "max_first_token_logit_error": max(
            (c.max_first_token_logit_error for c in scheduler_cases), default=0.0
        ),
        "is_passed_float32": all(c.is_passed("float32", logits_atol) for c in all_cases),
        "is_passed_low_precision": all(
            c.is_passed("bfloat16", logits_atol) for c in all_cases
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
    """运行全模式（full-decode / piecewise / full-and-piecewise）CUDA Graph 对齐验证，返
    回退出码（0 成功，1 失败）。"""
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

    device, _, tokenizer, model_config = prepare_cuda_model_config(model, revision, dtype)
    prompts_to_use = list(prompts) if prompts is not None else DEFAULT_PROMPTS
    sequences = [tokenizer.encode_chat_prompt(p) for p in prompts_to_use]
    budgets = (
        [max(2, int(max_new_tokens * scale)) for scale in DEFAULT_BUDGET_SCALES]
        if prompts is None
        else [max_new_tokens] * len(prompts_to_use)
    )
    arrivals = list(DEFAULT_ARRIVALS) if prompts is None else [0.0] * len(prompts_to_use)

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
        cudagraph_modes=[m.value for m in _ACTIVE_CUDAGRAPH_MODES],
        decoding="greedy, EOS disabled",
        thinking=False,
    )
    result = run_compare_cuda_graph(
        model_config=model_config,
        device=device,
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
    is_passed = (
        result["is_passed_float32"]
        if dtype == "float32"
        else result["is_passed_low_precision"]
    )
    if not is_passed:
        print(f"{dtype} CUDA Graph 正确性检查失败")
        return 1
    return 0


__all__ = [
    "DEFAULT_ARRIVALS",
    "DEFAULT_BUDGET_SCALES",
    "DEFAULT_PROMPTS",
    "PaddedDecodePlan",
    "RunnerParityCase",
    "SchedulerParityCase",
    "execute_compare_cuda_graph",
    "run_compare_cuda_graph",
]
