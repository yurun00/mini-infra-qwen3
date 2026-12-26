#!/usr/bin/env python3
r"""用 PyTorch Profiler 对比单步稳态 Decode 在 eager 与 cuda-graph 下的 Host CUDA Runtime
提交事件数。

复用 mini_infra.profiling（profile_scope + LaunchProfile）与主干 ModelRunner：
- 关闭 module 级 scope hooks（model=None），避免 mi_scope::* 的 CPU 事件干扰
  eager/cuda-graph 对照；
- Prefill、capture_model() 与至少 1 步预热 Decode 均在 Profiler 之外完成，确保仅捕获单步稳
  态 Decode；
- Profiler 本身会扰动延迟，本脚本只用于观察 cudaLaunchKernel / cuLaunchKernel /
  cudaGraphLaunch /
  cudaMemcpyAsync 等提交事件数量与 Trace 导出，性能结论以正式 benchmark 为准。

典型运行命令：
    python scripts/profiling/cuda_graph_launches.py \
      --batch-size 1 --prompt-length 128 --attention-backend flash \
      --output tmp/results/profile_cuda_graph_launches.local.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from mini_infra.config import (
    ATTENTION_BACKEND_KINDS,
    AttentionBackendKind,
    CudaGraphMode,
    parse_attention_backend_kind,
)
from mini_infra.core import KVCacheManager, num_blocks_for_tokens
from mini_infra.device import resolve_device, synchronize
from mini_infra.model import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    ModelConfig,
)
from mini_infra.profiling import LaunchProfile, ProfilerConfig, profile_scope
from mini_infra.worker import (
    BlockTableUpdate,
    CudaGraphCaptureProfile,
    ModelRunner,
    SeqInput,
    open_resource_pool,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对比单步稳态 Decode 在 eager 与 cuda-graph 下的 Host CUDA Runtime 提交事件数"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="模型 ID 或本地目录")
    parser.add_argument("--revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="单步并发 Decode 请求数（默认: %(default)s）",
    )
    parser.add_argument(
        "--prompt-length",
        type=int,
        default=128,
        help="每条合成 Prompt 的 Token 长度（默认: %(default)s）",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=16,
        help="Paged KV Cache physical block 大小（默认: %(default)s）",
    )
    parser.add_argument(
        "--warmup-decode-steps",
        type=int,
        default=1,
        help="进入 Profiler 前先执行的预热 Decode 步数（默认: %(default)s，吸收块表 gather 与 JIT）",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
        help="模型加载精度（默认: %(default)s）",
    )
    parser.add_argument(
        "--attention-backend",
        choices=ATTENTION_BACKEND_KINDS,
        default="flash",
        help="Attention 计算后端（默认: %(default)s）",
    )
    parser.add_argument(
        "--cudagraph-modes",
        nargs="+",
        choices=[m.value for m in CudaGraphMode],
        default=[CudaGraphMode.NONE.value, CudaGraphMode.FULL_DECODE.value],
        help="要对比剖析的 CUDA Graph 模式列表（默认: none full-decode）",
    )
    parser.add_argument(
        "--top-cpu",
        type=int,
        default=20,
        help="保留的 Top CPU 事件数量（默认: %(default)s）",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--tensorboard-dir",
        default=None,
        help="可选：导出 Chrome / TensorBoard Trace 的根目录（自动按 cudagraph_mode 分子目录）",
    )
    parser.add_argument(
        "--output",
        default="tmp/results/profile_cuda_graph_launches.local.json",
        help="结果 JSON 输出路径（默认: %(default)s）",
    )
    return parser.parse_args(argv)


def _make_synthetic_prompts(
    batch_size: int, prompt_length: int, vocab_size: int, seed: int
) -> list[list[int]]:
    generator = torch.Generator().manual_seed(seed)
    return [
        torch.randint(1, vocab_size, (prompt_length,), generator=generator).tolist()
        for _ in range(batch_size)
    ]


def _allocate_step_inputs(
    manager: KVCacheManager,
    token_seqs: Sequence[Sequence[int]],
    start_pos: int,
) -> tuple[list[SeqInput], list[tuple[int, tuple[int, ...]]]]:
    """为本步各槽位的新 Token 序列分配逻辑块，并组装 SeqInput 与块增量。"""
    seq_inputs: list[SeqInput] = []
    new_blocks_by_batch_slot: list[tuple[int, tuple[int, ...]]] = []
    for batch_slot_idx, token_ids in enumerate(token_seqs):
        allocated = manager.allocate_slots(batch_slot_idx, len(token_ids))
        assert allocated is not None
        if allocated:
            new_blocks_by_batch_slot.append((batch_slot_idx, allocated))
        seq_inputs.append(
            SeqInput(
                batch_slot_idx,
                token_ids,
                start_pos=start_pos,
            )
        )
    return seq_inputs, new_blocks_by_batch_slot


@torch.inference_mode()
def profile_single_decode_step(
    model_config: ModelConfig,
    device: torch.device | str,
    prompts: Sequence[Sequence[int]],
    *,
    block_size: int,
    attention_backend: AttentionBackendKind,
    cudagraph_mode: CudaGraphMode,
    warmup_decode_steps: int = 1,
    top_cpu: int = 20,
    tensorboard_dir: Path | None = None,
) -> tuple[LaunchProfile, CudaGraphCaptureProfile | None]:
    """完成 Prefill、可选 capture_model() 与预热 Decode 后，仅对单步稳态 Decode 采集
    LaunchProfile。"""
    resolved_device = resolve_device(device)
    batch_size = len(prompts)
    prompt_length = len(prompts[0])
    max_written_tokens = prompt_length + warmup_decode_steps + 1
    max_blocks_per_req = num_blocks_for_tokens(max_written_tokens, block_size)
    num_blocks = 1 + batch_size * max_blocks_per_req

    manager = KVCacheManager(block_size=block_size, num_blocks=num_blocks)
    runner = ModelRunner(
        model_config,
        resolved_device,
        block_size=block_size,
        attention_backend=attention_backend,
        cudagraph_mode=cudagraph_mode,
    )
    try:
        runner.initialize_input_batch(
            max_blocks_per_req,
            max_num_reqs=batch_size,
            max_num_tokens=max(batch_size, batch_size * prompt_length),
        )
        runner.initialize_kv_cache(num_blocks)

        capture_profile: CudaGraphCaptureProfile | None = None
        if cudagraph_mode != "none":
            capture_profile = runner.capture_model()

        # 1. Prefill 步（不纳入 Profiler）
        prefill_inputs, prefill_new_blocks = _allocate_step_inputs(manager, prompts, 0)
        last_tokens = runner.execute_model(
            prefill_inputs,
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=prefill_new_blocks
            ),
        ).next_tokens
        position = prompt_length

        # 2. 预热 Decode 步（不纳入 Profiler：吸收 JIT 与首次 Decode 块表 gather）
        for _ in range(warmup_decode_steps):
            warmup_inputs, warmup_new_blocks = _allocate_step_inputs(
                manager, [(token_id,) for token_id in last_tokens], position
            )
            last_tokens = runner.execute_model(
                warmup_inputs,
                block_table_update=BlockTableUpdate(
                    new_blocks_by_batch_slot=warmup_new_blocks
                ),
            ).next_tokens
            position += 1

        # 3. 准备待剖析的单步稳态 Decode（逻辑块分配在 Profiler 外完成）
        profile_inputs, profile_new_blocks = _allocate_step_inputs(
            manager, [(token_id,) for token_id in last_tokens], position
        )

        prof_config = ProfilerConfig(
            trace_dir=tensorboard_dir,
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            should_install_scope_hooks=False,
        )

        synchronize(resolved_device)
        with profile_scope(device=resolved_device, config=prof_config) as profiler:
            runner.execute_model(
                profile_inputs,
                block_table_update=BlockTableUpdate(
                    new_blocks_by_batch_slot=profile_new_blocks
                ),
            )
            synchronize(resolved_device)

        launch_profile = profiler.get_launch_profile(top_cpu=top_cpu)
        assert launch_profile is not None
        return launch_profile, capture_profile
    finally:
        runner.close()


def _build_environment(
    device: torch.device,
    *,
    model: str,
    revision: str,
    dtype: str,
    attention_backend: AttentionBackendKind,
) -> dict[str, Any]:
    return {
        "gpu": torch.cuda.get_device_name(device),
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "model": model,
        "revision": revision,
        "dtype": dtype,
        "attention_backend": attention_backend,
    }


def _validate_args(args: argparse.Namespace) -> None:
    if args.batch_size < 1:
        raise ValueError("batch_size 必须大于 0")
    if args.prompt_length < 1:
        raise ValueError("prompt_length 必须大于 0")
    if args.block_size < 1:
        raise ValueError("block_size 必须大于 0")
    if args.warmup_decode_steps < 0:
        raise ValueError("warmup_decode_steps 不能为负数")
    if args.top_cpu < 0:
        raise ValueError("top_cpu 不能为负数")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_args(args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA Graph launch 事件剖析实验需要 NVIDIA CUDA GPU")

    device = torch.device("cuda")
    attention_backend = parse_attention_backend_kind(args.attention_backend)
    model_config = ModelConfig.from_pretrained(
        args.model, args.revision, dtype=args.dtype
    )

    prompts = _make_synthetic_prompts(
        args.batch_size,
        args.prompt_length,
        model_config.vocab_size,
        args.seed,
    )
    tb_root = Path(args.tensorboard_dir) if args.tensorboard_dir else None

    cudagraph_modes: tuple[CudaGraphMode, ...] = tuple(
        CudaGraphMode.from_str(m) for m in args.cudagraph_modes
    )
    results: list[dict[str, Any]] = []
    with open_resource_pool():
        for cudagraph_mode in cudagraph_modes:
            launch_profile, capture_profile = profile_single_decode_step(
                model_config,
                device,
                prompts,
                block_size=args.block_size,
                attention_backend=attention_backend,
                cudagraph_mode=cudagraph_mode,
                warmup_decode_steps=args.warmup_decode_steps,
                top_cpu=args.top_cpu,
                tensorboard_dir=(
                    (tb_root / cudagraph_mode) if tb_root is not None else None
                ),
            )
            entry: dict[str, Any] = {
                "cudagraph_mode": cudagraph_mode,
                "launch_profile": launch_profile.to_dict(),
            }
            if capture_profile is not None:
                entry["capture_profile"] = capture_profile.to_dict()
            results.append(entry)

            print(
                "[%s] kernel_launch=%d, graph_launch=%d, memcpy=%d, raw_cuda_activities=%d"
                % (
                    cudagraph_mode,
                    launch_profile.kernel_launch_calls,
                    launch_profile.graph_launch_calls,
                    launch_profile.memcpy_calls,
                    launch_profile.raw_cuda_activity_event_count,
                )
            )
            for event in launch_profile.cuda_runtime_events:
                print(
                    "  %-28s calls=%-5d self_cpu_ms=%.3f"
                    % (event.name, event.calls, event.self_cpu_ms)
                )

    payload = {
        "environment": _build_environment(
            device,
            model=args.model,
            revision=args.revision,
            dtype=args.dtype,
            attention_backend=attention_backend,
        ),
        "config": {
            "batch_size": args.batch_size,
            "prompt_length": args.prompt_length,
            "block_size": args.block_size,
            "warmup_decode_steps": args.warmup_decode_steps,
            "dtype": args.dtype,
            "attention_backend": attention_backend,
            "top_cpu": args.top_cpu,
            "seed": args.seed,
        },
        "results": results,
        "note": (
            "Profiler 本身会扰动延迟；本实验仅用于观察单步稳态 Decode 的 Host CUDA Runtime "
            "提交事件数量（cudaLaunchKernel / cuLaunchKernel / cudaGraphLaunch / cudaMemcpyAsync），"
            "性能结论以正式 benchmark 为准。"
        ),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("结果已写入", output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
