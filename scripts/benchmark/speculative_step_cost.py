#!/usr/bin/env python3
r"""Speculative Decoding 单步开销微基准脚本（拆分 Target q=1、Draft q=1 与 Target
块验证 q=γ+1，对齐 chapter_11/benchmark_components.py）。

直接复用 ModelRunner + physical block pool 在固定 Prompt KV 上下文位置原地测量各原子步：
- Prompt 仅在初始化阶段 Prefill 一次，并一次性为 batch slot 0 预分配覆盖
  `prompt_len + max(draft_lengths) + 1` 的全部 physical block；
- 后续每次 repeat 均从 `start_pos = prompt_len` 覆写 `[prompt_len .. prompt_len + q - 1]`
  的 KV slot，跨 repeat 零 KV 位置漂移、计时区内零回滚开销；
- 原生支持 `eager` / `flash` attention backend 与全部 `CudaGraphMode`（Full/Piecewise），
  并计算 `draft/target` 比值、块验证放大比与各 Draft Length（γ）的理论盈亏平衡接受率。

典型运行命令：

    python scripts/benchmark/speculative_step_cost.py \
      --target-model Qwen/Qwen3-4B --draft-model Qwen/Qwen3-0.6B \
      --dtype float16 --attention-backend flash \
      --draft-lengths 1 2 4 8 --warmup 3 --repeats 10 \
      --output tmp/results/benchmark-speculative-step-cost.local.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from mini_infra.bench.efficiency import ModelCostProfile
from mini_infra.bench.env import git_info, gpu_info, require_cuda
from mini_infra.bench.stats import DistributionStats
from mini_infra.config import (
    ATTENTION_BACKEND_KINDS,
    AttentionBackendKind,
    CudaGraphMode,
    parse_attention_backend_kind,
)
from mini_infra.device import resolve_device, synchronize
from mini_infra.engine import Qwen3Tokenizer
from mini_infra.model import (
    DEFAULT_DRAFT_MODEL_ID,
    DEFAULT_TARGET_MODEL_ID,
    ModelConfig,
)
from mini_infra.worker import (
    BlockTableUpdate,
    ModelRunner,
    SeqInput,
    ensure_resource_pool,
    open_resource_pool,
)

DEFAULT_PROMPT = "请解释推测解码为什么需要验证候选 token。"
DEFAULT_OUTPUT_PATH = Path("tmp/results/benchmark-speculative-step-cost.local.json")


@dataclass(frozen=True)
class StepLatencyStats:
    """单个前向步的端到端墙钟、模型设备与输入准备延迟统计分布（ms）。"""

    wall_ms: DistributionStats
    model_ms: DistributionStats
    prepare_ms: DistributionStats

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_ms": self.wall_ms.to_dict(),
            "model_ms": self.model_ms.to_dict(),
            "prepare_ms": self.prepare_ms.to_dict(),
        }


@dataclass(frozen=True)
class VerifyStepCost:
    """单个 draft_length（γ）对应的 Target 块验证（q = γ + 1）延迟与理论盈亏平衡分析。

    estimated_draft_proposal_ms 按本地 vLLM V1 架构 DraftModelProposer 的每轮 γ 步前向估算
    （1 步追平 + γ - 1 步纯 1-Token 续步）；break_even_acceptance_rate 超过 1.0 表示即使
    100% 接受，该 γ 的纯模型开销也高于 target-only。
    """

    draft_length: int
    target_query_tokens: int
    target_block_ms: StepLatencyStats
    target_block_to_single_ratio: float
    estimated_draft_proposal_ms: float
    estimated_round_ms_without_control: float
    break_even_tokens_per_round: float
    break_even_accepted_tokens: float
    break_even_acceptance_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "draft_length": self.draft_length,
            "target_query_tokens": self.target_query_tokens,
            "target_block_ms": self.target_block_ms.to_dict(),
            "target_block_to_single_ratio": self.target_block_to_single_ratio,
            "estimated_draft_proposal_ms": self.estimated_draft_proposal_ms,
            "estimated_round_ms_without_control": (
                self.estimated_round_ms_without_control
            ),
            "break_even_tokens_per_round": self.break_even_tokens_per_round,
            "break_even_accepted_tokens": self.break_even_accepted_tokens,
            "break_even_acceptance_rate": self.break_even_acceptance_rate,
        }


@dataclass(frozen=True)
class SpeculativeStepCostResult:
    """Speculative Decoding 单步开销微基准完整结果。"""

    prompt_tokens: int
    draft_lengths: tuple[int, ...]
    block_size: int
    attention_backend: AttentionBackendKind
    cudagraph_mode: CudaGraphMode
    warmup: int
    repeats: int
    target_single_token: StepLatencyStats
    draft_single_token: StepLatencyStats
    draft_to_target_ratio: float
    verification: tuple[VerifyStepCost, ...]
    prompt_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "config": {
                "prompt_tokens": self.prompt_tokens,
                "draft_lengths": list(self.draft_lengths),
                "block_size": self.block_size,
                "attention_backend": self.attention_backend,
                "cudagraph_mode": self.cudagraph_mode.value,
                "warmup": self.warmup,
                "repeats": self.repeats,
                "draft_proposal_steps_per_round": (
                    "gamma (vLLM V1 catch-up + gamma-1 decode)"
                ),
            },
            "target_single_token": self.target_single_token.to_dict(),
            "draft_single_token": self.draft_single_token.to_dict(),
            "draft_to_target_ratio": self.draft_to_target_ratio,
            "verification": [entry.to_dict() for entry in self.verification],
        }
        if self.prompt_text is not None:
            data["config"]["prompt"] = self.prompt_text
        return data


def _measure_runner_step(
    runner: ModelRunner,
    seq_input: SeqInput,
    device: torch.device,
    *,
    warmup: int,
    repeats: int,
) -> StepLatencyStats:
    """在恒定 KV 上下文位置预热并重复测量单步 ModelRunner.execute_model 延迟。"""
    for _ in range(warmup):
        runner.execute_model([seq_input])

    wall_samples: list[float] = []
    model_samples: list[float] = []
    prepare_samples: list[float] = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        step_out = runner.execute_model([seq_input])
        synchronize(device)
        wall_samples.append((time.perf_counter() - start) * 1000.0)
        model_samples.append(step_out.model_ms)
        prepare_samples.append(step_out.prepare_ms)

    return StepLatencyStats(
        wall_ms=DistributionStats.from_samples(wall_samples),
        model_ms=DistributionStats.from_samples(model_samples),
        prepare_ms=DistributionStats.from_samples(prepare_samples),
    )


@contextmanager
def _open_prefilled_runner(
    model_config: ModelConfig,
    device: torch.device,
    prompt_ids: tuple[int, ...],
    *,
    num_req_blocks: int,
    max_num_tokens: int,
    block_size: int,
    attention_backend: AttentionBackendKind,
    cudagraph_mode: CudaGraphMode,
) -> Iterator[tuple[ModelRunner, int]]:
    """构造 ModelRunner、预分配固定 physical block 并一次性 Prefill Prompt，退出时确定性
    释放 Runner 资源。"""
    runner = ModelRunner(
        model_config,
        device,
        block_size=block_size,
        attention_backend=attention_backend,
        cudagraph_mode=cudagraph_mode,
    )
    try:
        runner.initialize_input_batch(
            max_blocks_per_req=num_req_blocks,
            max_num_reqs=1,
            max_num_tokens=max_num_tokens,
        )
        # block 0 固定为 null block，blocks 1..num_req_blocks 供 batch slot 0 独占
        runner.initialize_kv_cache(num_blocks=num_req_blocks + 1)
        if cudagraph_mode is not CudaGraphMode.NONE:
            runner.capture_model()
        block_ids = tuple(range(1, num_req_blocks + 1))
        prefill_out = runner.execute_model(
            [
                SeqInput(
                    batch_slot_idx=0,
                    token_ids=prompt_ids,
                    start_pos=0,
                    num_sampled_tokens=1,
                )
            ],
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=((0, block_ids),)
            ),
        )
        yield runner, prefill_out.next_tokens[0]
    finally:
        runner.close()


@torch.inference_mode()
def run_speculative_step_cost_benchmark(
    target_model_config: ModelConfig,
    draft_model_config: ModelConfig,
    device: torch.device | str,
    prompt_ids: Sequence[int],
    *,
    draft_lengths: Sequence[int] = (1, 2, 4, 8),
    warmup: int = 3,
    repeats: int = 10,
    block_size: int = 16,
    attention_backend: AttentionBackendKind = "eager",
    cudagraph_mode: CudaGraphMode | str = CudaGraphMode.NONE,
    prompt_text: str | None = None,
) -> SpeculativeStepCostResult:
    """运行 Speculative Decoding 单步开销微基准，拆分 Target/Draft 单步与块验证成本。"""
    prompt_tuple = tuple(int(tok) for tok in prompt_ids)
    if not prompt_tuple:
        raise ValueError("prompt_ids 不能为空")
    draft_len_tuple = tuple(int(k) for k in draft_lengths)
    if not draft_len_tuple or any(k < 1 for k in draft_len_tuple):
        raise ValueError("draft_lengths 必须非空且每项 >= 1")
    if warmup < 0:
        raise ValueError(f"warmup 不能小于 0，实际为 {warmup}")
    if repeats < 1:
        raise ValueError(f"repeats 必须 >= 1，实际为 {repeats}")
    if block_size < 1:
        raise ValueError(f"block_size 必须 >= 1，实际为 {block_size}")

    resolved_backend = parse_attention_backend_kind(attention_backend)
    resolved_cg_mode = CudaGraphMode.from_str(cudagraph_mode)
    resolved_device = resolve_device(device)
    if resolved_cg_mode is not CudaGraphMode.NONE and resolved_device.type != "cuda":
        raise ValueError(f"cuda graph 仅支持 CUDA 设备，实际为 {resolved_device}")
    if target_model_config.vocab_size != draft_model_config.vocab_size:
        raise ValueError(
            "Target 与 Draft 词表大小不一致："
            f"{target_model_config.vocab_size} != {draft_model_config.vocab_size}"
        )

    prompt_len = len(prompt_tuple)
    max_query = max(draft_len_tuple) + 1
    total_tokens = prompt_len + max_query
    num_req_blocks = (total_tokens + block_size - 1) // block_size
    max_num_tokens = max(prompt_len, max_query)

    with (
        ensure_resource_pool(),
        _open_prefilled_runner(
            target_model_config,
            resolved_device,
            prompt_tuple,
            num_req_blocks=num_req_blocks,
            max_num_tokens=max_num_tokens,
            block_size=block_size,
            attention_backend=resolved_backend,
            cudagraph_mode=resolved_cg_mode,
        ) as (target_runner, first_ref_token),
        _open_prefilled_runner(
            draft_model_config,
            resolved_device,
            prompt_tuple,
            num_req_blocks=num_req_blocks,
            max_num_tokens=max(prompt_len, 1),
            block_size=block_size,
            attention_backend=resolved_backend,
            cudagraph_mode=resolved_cg_mode,
        ) as (draft_runner, _),
    ):
        # 直接在已 Prefill 的 target_runner 上贪心续步产出 max_query 个参考 Token；
        # 后续测量均从 start_pos = prompt_len 原地覆写，不污染 Prompt KV。
        reference_tokens: list[int] = [first_ref_token]
        for step_offset in range(max_query - 1):
            step_out = target_runner.execute_model(
                [
                    SeqInput(
                        batch_slot_idx=0,
                        token_ids=(reference_tokens[-1],),
                        start_pos=prompt_len + step_offset,
                        num_sampled_tokens=1,
                    )
                ]
            )
            reference_tokens.append(step_out.next_tokens[0])

        single_seq = SeqInput(
            batch_slot_idx=0,
            token_ids=(reference_tokens[0],),
            start_pos=prompt_len,
            num_sampled_tokens=1,
        )
        target_single = _measure_runner_step(
            target_runner, single_seq, resolved_device, warmup=warmup, repeats=repeats
        )
        draft_single = _measure_runner_step(
            draft_runner, single_seq, resolved_device, warmup=warmup, repeats=repeats
        )

        t_target_mean = target_single.wall_ms.mean
        t_draft_mean = draft_single.wall_ms.mean
        draft_to_target_ratio = t_draft_mean / t_target_mean if t_target_mean > 0 else 0.0

        verification_entries: list[VerifyStepCost] = []
        for draft_length in draft_len_tuple:
            query_len = draft_length + 1
            verify_seq = SeqInput(
                batch_slot_idx=0,
                token_ids=tuple(reference_tokens[:query_len]),
                start_pos=prompt_len,
                num_sampled_tokens=query_len,
            )
            target_block = _measure_runner_step(
                target_runner,
                verify_seq,
                resolved_device,
                warmup=warmup,
                repeats=repeats,
            )
            t_verify_mean = target_block.wall_ms.mean
            block_ratio = t_verify_mean / t_target_mean if t_target_mean > 0 else 0.0
            est_draft_ms = draft_length * t_draft_mean
            est_round_ms = est_draft_ms + t_verify_mean
            break_even_tokens = est_round_ms / t_target_mean if t_target_mean > 0 else 0.0
            break_even_accepted = max(0.0, break_even_tokens - 1.0)
            break_even_rate = break_even_accepted / draft_length
            verification_entries.append(
                VerifyStepCost(
                    draft_length=draft_length,
                    target_query_tokens=query_len,
                    target_block_ms=target_block,
                    target_block_to_single_ratio=block_ratio,
                    estimated_draft_proposal_ms=est_draft_ms,
                    estimated_round_ms_without_control=est_round_ms,
                    break_even_tokens_per_round=break_even_tokens,
                    break_even_accepted_tokens=break_even_accepted,
                    break_even_acceptance_rate=break_even_rate,
                )
            )

    return SpeculativeStepCostResult(
        prompt_tokens=prompt_len,
        draft_lengths=draft_len_tuple,
        block_size=block_size,
        attention_backend=resolved_backend,
        cudagraph_mode=resolved_cg_mode,
        warmup=warmup,
        repeats=repeats,
        target_single_token=target_single,
        draft_single_token=draft_single,
        draft_to_target_ratio=draft_to_target_ratio,
        verification=tuple(verification_entries),
        prompt_text=prompt_text,
    )


def format_speculative_step_cost_table(result: SpeculativeStepCostResult) -> str:
    """将单步开销微基准结果格式化为列对齐终端表格。"""
    lines = [
        f"Speculative Step Cost Microbenchmark "
        f"(prompt_tokens={result.prompt_tokens}, backend={result.attention_backend}, "
        f"cudagraph={result.cudagraph_mode.value}, warmup={result.warmup}, repeats={result.repeats})",
        f"  Target q=1 : wall {result.target_single_token.wall_ms.mean:.3f} ms "
        f"(median {result.target_single_token.wall_ms.median:.3f} ms, "
        f"model {result.target_single_token.model_ms.mean:.3f} ms)",
        f"  Draft  q=1 : wall {result.draft_single_token.wall_ms.mean:.3f} ms "
        f"(median {result.draft_single_token.wall_ms.median:.3f} ms, "
        f"model {result.draft_single_token.model_ms.mean:.3f} ms) | "
        f"draft/target = {result.draft_to_target_ratio:.3f}x",
        "",
    ]
    header = [
        "gamma",
        "q_len",
        "target_block_ms",
        "block/q1",
        "est_draft_ms",
        "est_round_ms",
        "be_tokens",
        "be_acc_rate",
    ]
    rows = [
        [
            str(e.draft_length),
            str(e.target_query_tokens),
            f"{e.target_block_ms.wall_ms.mean:.3f}",
            f"{e.target_block_to_single_ratio:.3f}x",
            f"{e.estimated_draft_proposal_ms:.3f}",
            f"{e.estimated_round_ms_without_control:.3f}",
            f"{e.break_even_tokens_per_round:.2f}",
            f"{e.break_even_acceptance_rate * 100:.1f}%",
        ]
        for e in result.verification
    ]
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    lines.append(" | ".join(h.rjust(widths[i]) for i, h in enumerate(header)))
    lines.append("-+-".join("-" * w for w in widths))
    for row in rows:
        lines.append(" | ".join(val.rjust(widths[i]) for i, val in enumerate(row)))
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="拆分测量 Target q=1、Draft q=1 与 Target 块验证 q=γ+1 单步开销"
    )
    parser.add_argument("--target-model", default=DEFAULT_TARGET_MODEL_ID)
    parser.add_argument("--draft-model", default=DEFAULT_DRAFT_MODEL_ID)
    parser.add_argument("--target-revision", default=None)
    parser.add_argument("--draft-revision", default=None)
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16", "float32"),
        default="float16",
        help="模型加载精度（默认: %(default)s）",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--draft-lengths",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8],
        help="要扫描的 Draft Length（γ）列表（默认: 1 2 4 8）",
    )
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument(
        "--attention-backend",
        choices=list(ATTENTION_BACKEND_KINDS),
        default="flash",
        help="Attention 核心计算后端（默认: %(default)s）",
    )
    parser.add_argument(
        "--cudagraph-mode",
        choices=[m.value for m in CudaGraphMode],
        default=CudaGraphMode.NONE.value,
        help="CUDA Graph 模式（默认: %(default)s）",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="JSON 输出路径（建议写入 tmp/ 或 *.local.json，默认: %(default)s）",
    )
    return parser.parse_args(argv)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cuda_memory_snapshot(device: torch.device) -> dict[str, int]:
    if device.type != "cuda":
        return {}
    torch.cuda.synchronize(device)
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "max_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = require_cuda()
    _set_seed(args.seed)

    target_model_config = ModelConfig.from_pretrained(
        args.target_model, revision=args.target_revision, dtype=args.dtype
    )
    draft_model_config = ModelConfig.from_pretrained(
        args.draft_model, revision=args.draft_revision, dtype=args.dtype
    )
    if target_model_config.vocab_size != draft_model_config.vocab_size:
        raise ValueError(
            "Target Model 与 Draft Model 词表大小不一致："
            f"{target_model_config.vocab_size} != {draft_model_config.vocab_size}"
        )

    assert target_model_config.resolved_dir is not None
    tokenizer = Qwen3Tokenizer(target_model_config.resolved_dir)
    prompt_ids = tokenizer.encode_chat_prompt(args.prompt)

    with open_resource_pool() as resource_pool:
        target_model = resource_pool.acquire_model(target_model_config, device)
        draft_model = resource_pool.acquire_model(draft_model_config, device)

        model_memory = {
            "target_parameter_bytes": ModelCostProfile.from_model(
                target_model
            ).weight_bytes,
            "draft_parameter_bytes": ModelCostProfile.from_model(
                draft_model
            ).weight_bytes,
            "cuda_memory_after_load": _cuda_memory_snapshot(device),
        }

        result = run_speculative_step_cost_benchmark(
            target_model_config,
            draft_model_config,
            device,
            prompt_ids,
            draft_lengths=args.draft_lengths,
            warmup=args.warmup,
            repeats=args.repeats,
            block_size=args.block_size,
            attention_backend=parse_attention_backend_kind(args.attention_backend),
            cudagraph_mode=CudaGraphMode.from_str(args.cudagraph_mode),
            prompt_text=args.prompt,
        )

    payload: dict[str, Any] = {
        "git": git_info(),
        "environment": {
            **gpu_info(device),
            "target_model": args.target_model,
            "draft_model": args.draft_model,
            "dtype": args.dtype,
        },
        "model_memory": model_memory,
        **result.to_dict(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"结果已写入 {args.output}")
    print()
    print(format_speculative_step_cost_table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
