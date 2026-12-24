#!/usr/bin/env python3
r"""Speculative Decoding 单步开销微基准入口脚本
（对齐 chapter_11/benchmark_components.py）。

拆分测量 Target q=1、Draft q=1 与 Target 块验证 q=γ+1 在固定 Prompt KV 下的单步成本，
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
from pathlib import Path
from typing import Any

import torch

from mini_infra.bench.efficiency import ModelCostProfile
from mini_infra.bench.env import git_info, gpu_info, require_cuda
from mini_infra.bench.speculative_step_cost import (
    format_speculative_step_cost_table,
    run_speculative_step_cost_benchmark,
)
from mini_infra.engine import Qwen3Tokenizer
from mini_infra.model import (
    ATTENTION_BACKEND_KINDS,
    DEFAULT_DRAFT_MODEL_ID,
    DEFAULT_TARGET_MODEL_ID,
    ModelConfig,
    parse_attention_backend_kind,
    resolve_model_directory,
)
from mini_infra.worker import CudaGraphMode, WorkerResourcePool

DEFAULT_PROMPT = "请解释推测解码为什么需要验证候选 token。"
DEFAULT_OUTPUT_PATH = Path("tmp/results/benchmark-speculative-step-cost.local.json")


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

    target_dir = resolve_model_directory(args.target_model, args.target_revision)
    tokenizer = Qwen3Tokenizer(target_dir)
    prompt_ids = tokenizer.encode_chat_prompt(args.prompt)

    target_model_config = ModelConfig(
        args.target_model, revision=args.target_revision, dtype=args.dtype
    )
    draft_model_config = ModelConfig(
        args.draft_model, revision=args.draft_revision, dtype=args.dtype
    )

    with WorkerResourcePool() as resource_pool:
        target_model = resource_pool.acquire_model(target_model_config, device)
        draft_model = resource_pool.acquire_model(draft_model_config, device)
        if target_model.config.vocab_size != draft_model.config.vocab_size:
            raise ValueError(
                "Target Model 与 Draft Model 词表大小不一致："
                f"{target_model.config.vocab_size} != {draft_model.config.vocab_size}"
            )

        model_memory = {
            "target_parameter_bytes": ModelCostProfile.from_model(
                target_model
            ).weight_bytes,
            "draft_parameter_bytes": ModelCostProfile.from_model(
                draft_model
            ).weight_bytes,
            "cuda_after_load": _cuda_memory_snapshot(device),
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
            resource_pool=resource_pool,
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
