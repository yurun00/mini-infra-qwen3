#!/usr/bin/env python3
r"""KV Cache Offloading 真实 Decode 步级停顿隔离微基准脚本（仅 CUDA）。

在真实 `ModelRunner` 固定 2-seq Decode 步上，使用 3 段互不相交的 GPU 物理块区域
（slot 0 / slot 1 / 独立 H2D 目标区，零读写竞态）隔离对比三种执行模式：
1. `control decode`：无后台传输时的纯 2-seq Decode 步基准延迟；
2. `sync blocking`：先同步完成双向 D2H + H2D 拷贝，再执行 Decode 步；
3. `async dual-stream`：在独立 `store_stream` / `load_stream` 上异步发起 D2H + H2D，
   同时推进 Decode 步计算，量化异步双流隐藏的 Decode 停顿占比。

原生支持 `eager` / `flash` attention backend、`CudaGraphMode` 与多拷贝后端横评。

典型运行命令：

    python scripts/benchmark/kv_offloading/decode_stall.py \
      --dtype bfloat16 --attention-backend flash --context-tokens 512 \
      --warmup 3 --repeats 10 \
      --output tmp/benchmark/kv-offloading-decode-stall.local.json
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from _common import (
    DTYPE_MAP,
    ProgressCallback,
    build_base_payload,
    emit_progress,
    print_progress,
    render_table,
    resolve_available_backends,
    set_seed,
    write_json_output,
)

from mini_infra.bench.env import require_cuda
from mini_infra.bench.stats import DistributionStats
from mini_infra.bench.synthetic import make_sequence
from mini_infra.block_table import BlockTableUpdate
from mini_infra.config import (
    ATTENTION_BACKEND_KINDS,
    AttentionBackendKind,
    CudaGraphMode,
    parse_attention_backend_kind,
)
from mini_infra.device import resolve_device, synchronize
from mini_infra.model import DEFAULT_MODEL_ID, ModelConfig
from mini_infra.worker import (
    TRANSFER_BACKEND_KINDS,
    BatchCopyBackend,
    CpuPinnedBlockCache,
    ModelRunner,
    SeqInput,
    TransferBackendKind,
    create_batch_copy_backend,
    ensure_resource_pool,
    open_resource_pool,
)

DEFAULT_OUTPUT_PATH = Path("tmp/benchmark/kv-offloading-decode-stall.local.json")


@dataclass(frozen=True)
class DecodeStallEntry:
    """单个拷贝后端下固定 2-seq `ModelRunner` Decode 步的停顿隔离指标。"""

    backend: TransferBackendKind
    control_decode_wall_ms: DistributionStats
    control_decode_model_ms: DistributionStats
    sync_copy_wall_ms: DistributionStats
    sync_total_wall_ms: DistributionStats
    sync_stall_increment_ms: float
    async_decode_wall_ms: DistributionStats
    async_decode_model_ms: DistributionStats
    async_total_wall_ms: DistributionStats
    async_decode_slowdown_ms: float
    async_vs_sync_speedup: float
    async_hidden_stall_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "control_decode_wall_ms": self.control_decode_wall_ms.to_dict(),
            "control_decode_model_ms": self.control_decode_model_ms.to_dict(),
            "sync_copy_wall_ms": self.sync_copy_wall_ms.to_dict(),
            "sync_total_wall_ms": self.sync_total_wall_ms.to_dict(),
            "sync_stall_increment_ms": self.sync_stall_increment_ms,
            "async_decode_wall_ms": self.async_decode_wall_ms.to_dict(),
            "async_decode_model_ms": self.async_decode_model_ms.to_dict(),
            "async_total_wall_ms": self.async_total_wall_ms.to_dict(),
            "async_decode_slowdown_ms": self.async_decode_slowdown_ms,
            "async_vs_sync_speedup": self.async_vs_sync_speedup,
            "async_hidden_stall_ratio": self.async_hidden_stall_ratio,
        }


@dataclass(frozen=True)
class DecodeStallBenchmarkResult:
    """真实 Decode 步级停顿隔离微基准完整结果。"""

    device: str
    dtype: str
    block_size: int
    bytes_per_block: int
    context_tokens: int
    copy_blocks_each_direction: int
    copy_bytes_each_direction: int
    attention_backend: AttentionBackendKind
    cudagraph_mode: CudaGraphMode
    warmup: int
    repeats: int
    backends: tuple[TransferBackendKind, ...]
    entries: tuple[DecodeStallEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "device": self.device,
                "dtype": self.dtype,
                "block_size": self.block_size,
                "bytes_per_block": self.bytes_per_block,
                "context_tokens": self.context_tokens,
                "copy_blocks_each_direction": self.copy_blocks_each_direction,
                "copy_bytes_each_direction": self.copy_bytes_each_direction,
                "attention_backend": self.attention_backend,
                "cudagraph_mode": self.cudagraph_mode.value,
                "warmup": self.warmup,
                "repeats": self.repeats,
                "backends": list(self.backends),
            },
            "entries": [entry.to_dict() for entry in self.entries],
        }


@contextmanager
def _open_two_seq_decode_runner(
    model_config: ModelConfig,
    device: torch.device,
    *,
    context_tokens: int,
    block_size: int,
    attention_backend: AttentionBackendKind,
    cudagraph_mode: CudaGraphMode,
    seed: int,
    on_progress: ProgressCallback | None = None,
) -> Iterator[tuple[ModelRunner, tuple[SeqInput, SeqInput], int]]:
    """构造固定 2-seq Decode 的 `ModelRunner` 并预分配 3 段不相交物理块。

    块号划分（block 0 为 null block）：
    - slot 0 独占 `[1 .. req_blocks]`；
    - slot 1 独占 `[req_blocks + 1 .. 2 * req_blocks]`；
    - H2D 目标区独占 `[2 * req_blocks + 1 .. 2 * req_blocks + copy_blocks]`，
      确保异步并发拷贝与活跃 Decode 零读写竞态。
    """
    num_full_blocks = context_tokens // block_size
    req_blocks = (context_tokens + 1 + block_size - 1) // block_size
    total_gpu_blocks = 1 + 2 * req_blocks + num_full_blocks

    emit_progress(
        on_progress,
        "[decode_stall] 加载模型并初始化 KV Cache "
        f"(attn={attention_backend}, cg={cudagraph_mode.value})...",
    )
    runner = ModelRunner(
        model_config,
        device,
        block_size=block_size,
        attention_backend=attention_backend,
        cudagraph_mode=cudagraph_mode,
    )
    try:
        runner.initialize_input_batch(
            max_blocks_per_req=req_blocks,
            max_num_reqs=2,
            max_num_tokens=max(2 * context_tokens, 2),
        )
        runner.initialize_kv_cache(num_blocks=total_gpu_blocks)
        if cudagraph_mode is not CudaGraphMode.NONE:
            emit_progress(
                on_progress,
                f"[decode_stall] 捕获 CUDA Graph ({cudagraph_mode.value})...",
            )
            runner.capture_model()

        emit_progress(
            on_progress,
            f"[decode_stall] 执行 2-seq prefill (context_tokens={context_tokens})...",
        )

        slot0_blocks = tuple(range(1, req_blocks + 1))
        slot1_blocks = tuple(range(req_blocks + 1, 2 * req_blocks + 1))
        prompt0 = tuple(
            make_sequence(context_tokens, model_config.vocab_size, salt=seed + 101)
        )
        prompt1 = tuple(
            make_sequence(context_tokens, model_config.vocab_size, salt=seed + 202)
        )
        prefill_out = runner.execute_model(
            [
                SeqInput(
                    batch_slot_idx=0,
                    token_ids=prompt0,
                    start_pos=0,
                    num_sampled_tokens=1,
                ),
                SeqInput(
                    batch_slot_idx=1,
                    token_ids=prompt1,
                    start_pos=0,
                    num_sampled_tokens=1,
                ),
            ],
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=((0, slot0_blocks), (1, slot1_blocks))
            ),
        )
        decode_inputs = (
            SeqInput(
                batch_slot_idx=0,
                token_ids=(prefill_out.next_tokens[0],),
                start_pos=context_tokens,
                num_sampled_tokens=1,
            ),
            SeqInput(
                batch_slot_idx=1,
                token_ids=(prefill_out.next_tokens[1],),
                start_pos=context_tokens,
                num_sampled_tokens=1,
            ),
        )
        yield runner, decode_inputs, req_blocks
    finally:
        runner.close()


def _measure_decode_stall_for_backend(
    runner: ModelRunner,
    decode_inputs: tuple[SeqInput, SeqInput],
    copy_backend: BatchCopyBackend,
    *,
    d2h_gpu_ids: tuple[int, ...],
    h2d_gpu_ids: tuple[int, ...],
    cpu_ids: tuple[int, ...],
    device: torch.device,
    load_stream: torch.cuda.Stream,
    store_stream: torch.cuda.Stream,
    warmup: int,
    repeats: int,
) -> DecodeStallEntry:
    """在单个批量拷贝后端上测量无传输 / 同步拷贝 / 异步双流的 Decode 停顿指标。"""
    # 预填 CPU 缓存，确保 H2D 搬移有效数据（使用非空流兼容 cuMemcpyBatchAsync）
    copy_backend.copy_blocks(d2h_gpu_ids, cpu_ids, is_h2d=False, stream=store_stream)
    store_stream.synchronize()

    def _trial_control() -> tuple[float, float]:
        synchronize(device)
        t_start = time.perf_counter()
        out = runner.execute_model(decode_inputs)
        decode_wall_ms = (time.perf_counter() - t_start) * 1000.0
        return decode_wall_ms, out.model_ms

    def _trial_sync_blocking() -> tuple[float, float]:
        synchronize(device)
        t_start = time.perf_counter()
        copy_backend.copy_blocks(d2h_gpu_ids, cpu_ids, is_h2d=False, stream=store_stream)
        store_stream.synchronize()
        copy_backend.copy_blocks(cpu_ids, h2d_gpu_ids, is_h2d=True, stream=load_stream)
        load_stream.synchronize()
        copy_wall_ms = (time.perf_counter() - t_start) * 1000.0
        runner.execute_model(decode_inputs)
        total_wall_ms = (time.perf_counter() - t_start) * 1000.0
        return copy_wall_ms, total_wall_ms

    def _launch_dual_stream_copies() -> None:
        copy_backend.copy_blocks(d2h_gpu_ids, cpu_ids, is_h2d=False, stream=store_stream)
        copy_backend.copy_blocks(cpu_ids, h2d_gpu_ids, is_h2d=True, stream=load_stream)

    def _trial_async_dual_stream() -> tuple[float, float, float]:
        synchronize(device)
        t_start = time.perf_counter()
        out = runner.execute_model(
            decode_inputs, on_async_work=_launch_dual_stream_copies
        )
        decode_wall_ms = (time.perf_counter() - t_start) * 1000.0
        store_stream.synchronize()
        load_stream.synchronize()
        total_wall_ms = (time.perf_counter() - t_start) * 1000.0
        return decode_wall_ms, out.model_ms, total_wall_ms

    for _ in range(warmup):
        _trial_control()
        _trial_sync_blocking()
        _trial_async_dual_stream()

    ctrl_samples = [_trial_control() for _ in range(repeats)]
    sync_samples = [_trial_sync_blocking() for _ in range(repeats)]
    async_samples = [_trial_async_dual_stream() for _ in range(repeats)]

    ctrl_decode_wall = DistributionStats.from_samples([s[0] for s in ctrl_samples])
    ctrl_decode_model = DistributionStats.from_samples([s[1] for s in ctrl_samples])
    sync_copy_wall = DistributionStats.from_samples([s[0] for s in sync_samples])
    sync_total_wall = DistributionStats.from_samples([s[1] for s in sync_samples])
    async_decode_wall = DistributionStats.from_samples([s[0] for s in async_samples])
    async_decode_model = DistributionStats.from_samples([s[1] for s in async_samples])
    async_total_wall = DistributionStats.from_samples([s[2] for s in async_samples])

    sync_stall_increment_ms = sync_total_wall.median - ctrl_decode_wall.median
    async_decode_slowdown_ms = async_decode_wall.median - ctrl_decode_wall.median
    async_vs_sync_speedup = (
        sync_total_wall.median / async_total_wall.median
        if async_total_wall.median > 0.0
        else 0.0
    )
    async_extra_wall_ms = max(0.0, async_total_wall.median - ctrl_decode_wall.median)
    async_hidden_stall_ratio = (
        max(0.0, 1.0 - async_extra_wall_ms / sync_copy_wall.median)
        if sync_copy_wall.median > 0.0
        else 0.0
    )
    return DecodeStallEntry(
        backend=copy_backend.backend_name,
        control_decode_wall_ms=ctrl_decode_wall,
        control_decode_model_ms=ctrl_decode_model,
        sync_copy_wall_ms=sync_copy_wall,
        sync_total_wall_ms=sync_total_wall,
        sync_stall_increment_ms=sync_stall_increment_ms,
        async_decode_wall_ms=async_decode_wall,
        async_decode_model_ms=async_decode_model,
        async_total_wall_ms=async_total_wall,
        async_decode_slowdown_ms=async_decode_slowdown_ms,
        async_vs_sync_speedup=async_vs_sync_speedup,
        async_hidden_stall_ratio=async_hidden_stall_ratio,
    )


@torch.inference_mode()
def run_decode_stall_benchmark(
    model_config: ModelConfig,
    device: torch.device | str,
    *,
    context_tokens: int = 512,
    block_size: int = 16,
    attention_backend: AttentionBackendKind = "flash",
    cudagraph_mode: CudaGraphMode | str = CudaGraphMode.FULL_AND_PIECEWISE,
    backends: Sequence[TransferBackendKind] | None = None,
    warmup: int = 3,
    repeats: int = 10,
    seed: int = 13,
    on_progress: ProgressCallback | None = None,
) -> DecodeStallBenchmarkResult:
    """运行固定 2-seq Decode 步在无传输 / 同步拷贝 / 异步双流下的停顿隔离微基准。"""
    resolved_device = resolve_device(device)
    if resolved_device.type != "cuda":
        raise ValueError(f"decode_stall 微基准仅支持 CUDA 设备，实际为 {resolved_device}")
    if block_size < 1:
        raise ValueError(f"block_size 必须 >= 1，实际为 {block_size}")
    if warmup < 0:
        raise ValueError(f"warmup 不能小于 0，实际为 {warmup}")
    if repeats < 1:
        raise ValueError(f"repeats 必须 >= 1，实际为 {repeats}")
    num_full_blocks = context_tokens // block_size
    if num_full_blocks < 1:
        raise ValueError(
            f"decode_stall 要求 context_tokens ({context_tokens}) >= "
            f"block_size ({block_size})"
        )

    resolved_attn = parse_attention_backend_kind(attention_backend)
    resolved_cg = CudaGraphMode.from_str(cudagraph_mode)
    resolved_backends = resolve_available_backends(resolved_device, backends)

    with (
        ensure_resource_pool(),
        _open_two_seq_decode_runner(
            model_config,
            resolved_device,
            context_tokens=context_tokens,
            block_size=block_size,
            attention_backend=resolved_attn,
            cudagraph_mode=resolved_cg,
            seed=seed,
            on_progress=on_progress,
        ) as (runner, decode_inputs, req_blocks),
    ):
        gpu_cache = runner._require_block_cache()
        cpu_cache = CpuPinnedBlockCache(
            num_layers=gpu_cache.spec.num_layers,
            num_cpu_blocks=num_full_blocks,
            block_size=block_size,
            num_kv_heads=gpu_cache.spec.num_kv_heads,
            head_dim=gpu_cache.spec.head_dim,
            dtype=model_config.torch_dtype,
            is_pinned=True,
        )
        bytes_per_block = cpu_cache.bytes_per_block
        load_stream = torch.cuda.Stream(device=resolved_device)
        store_stream = torch.cuda.Stream(device=resolved_device)

        # D2H 读 slot 1 只读历史满块；H2D 写第三段独立目标块（零竞态）
        d2h_gpu_ids = tuple(range(req_blocks + 1, req_blocks + 1 + num_full_blocks))
        h2d_gpu_ids = tuple(
            range(2 * req_blocks + 1, 2 * req_blocks + 1 + num_full_blocks)
        )
        cpu_ids = tuple(range(num_full_blocks))

        entries: list[DecodeStallEntry] = []
        total_backends = len(resolved_backends)
        try:
            for backend_number, backend_name in enumerate(resolved_backends, 1):
                emit_progress(
                    on_progress,
                    f"[decode_stall] [{backend_number}/{total_backends}] "
                    f"测量 backend={backend_name} "
                    f"(warmup={warmup}, repeats={repeats})...",
                )
                copy_backend = create_batch_copy_backend(
                    gpu_cache, cpu_cache, preferred_backend=backend_name
                )
                try:
                    entry = _measure_decode_stall_for_backend(
                        runner,
                        decode_inputs,
                        copy_backend,
                        d2h_gpu_ids=d2h_gpu_ids,
                        h2d_gpu_ids=h2d_gpu_ids,
                        cpu_ids=cpu_ids,
                        device=resolved_device,
                        load_stream=load_stream,
                        store_stream=store_stream,
                        warmup=warmup,
                        repeats=repeats,
                    )
                    entries.append(entry)
                    emit_progress(
                        on_progress,
                        f"[decode_stall] [{backend_number}/{total_backends}] "
                        f"{backend_name} 完成: "
                        f"ctrl={entry.control_decode_wall_ms.median:.2f}ms, "
                        f"sync={entry.sync_total_wall_ms.median:.2f}ms, "
                        f"async={entry.async_total_wall_ms.median:.2f}ms "
                        f"({entry.async_vs_sync_speedup:.2f}x)",
                    )
                finally:
                    copy_backend.close()
        finally:
            del cpu_cache

    return DecodeStallBenchmarkResult(
        device=str(resolved_device),
        dtype=model_config.dtype,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        context_tokens=context_tokens,
        copy_blocks_each_direction=num_full_blocks,
        copy_bytes_each_direction=num_full_blocks * bytes_per_block,
        attention_backend=resolved_attn,
        cudagraph_mode=resolved_cg,
        warmup=warmup,
        repeats=repeats,
        backends=resolved_backends,
        entries=tuple(entries),
    )


def format_decode_stall_table(result: DecodeStallBenchmarkResult) -> str:
    """将真实 Decode 步级停顿隔离结果格式化为终端表格。"""
    lines = [
        f"KV Offloading ModelRunner Decode Stall Microbenchmark "
        f"(device={result.device}, dtype={result.dtype}, ctx={result.context_tokens}, "
        f"copy={result.copy_blocks_each_direction} blk/dir "
        f"[{result.copy_bytes_each_direction / 2**20:.2f} MiB], "
        f"attn={result.attention_backend}, cg={result.cudagraph_mode.value}, "
        f"warmup={result.warmup}, repeats={result.repeats})",
    ]
    headers = [
        "backend",
        "ctrl_ms",
        "sync_cp",
        "sync_tot",
        "sync_stl",
        "async_dec",
        "async_dec_dlt",
        "async_tot",
        "vs_sync",
        "hidden",
    ]
    rows = [
        [
            e.backend,
            f"{e.control_decode_wall_ms.median:.2f}",
            f"{e.sync_copy_wall_ms.median:.2f}",
            f"{e.sync_total_wall_ms.median:.2f}",
            f"{e.sync_stall_increment_ms:+.2f}",
            f"{e.async_decode_wall_ms.median:.2f}",
            f"{e.async_decode_slowdown_ms:+.2f}",
            f"{e.async_total_wall_ms.median:.2f}",
            f"{e.async_vs_sync_speedup:.2f}x",
            f"{e.async_hidden_stall_ratio * 100:.1f}%",
        ]
        for e in result.entries
    ]
    lines.extend(render_table(headers, rows, left_aligned_cols=frozenset({0})))
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KV Cache Offloading 真实 Decode 步级停顿隔离微基准（仅 CUDA）"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--dtype",
        choices=list(DTYPE_MAP),
        default="bfloat16",
        help="模型与缓存数据类型（默认: %(default)s）",
    )
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument(
        "--context-tokens",
        type=int,
        default=512,
        help="每个 Decode 序列的固定上下文长度（默认: %(default)s）",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=list(TRANSFER_BACKEND_KINDS),
        default=None,
        help="显式指定参与对比的批量拷贝后端列表（默认自动探测当前设备全部可用后端）",
    )
    parser.add_argument(
        "--attention-backend",
        choices=list(ATTENTION_BACKEND_KINDS),
        default="flash",
        help="ModelRunner 使用的 Attention 后端（默认: %(default)s）",
    )
    parser.add_argument(
        "--cudagraph-mode",
        choices=[m.value for m in CudaGraphMode],
        default=CudaGraphMode.FULL_AND_PIECEWISE.value,
        help="ModelRunner 使用的 CUDA Graph 模式（默认: %(default)s）",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="JSON 输出路径（建议写入 tmp/ 或 *.local.json，默认: %(default)s）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = require_cuda()
    set_seed(args.seed)

    print_progress(f"[decode_stall] 解析模型配置 {args.model} (dtype={args.dtype})...")
    model_config = ModelConfig.from_pretrained(
        args.model, revision=args.revision, dtype=args.dtype
    )
    attention_backend = parse_attention_backend_kind(args.attention_backend)
    cudagraph_mode = CudaGraphMode.from_str(args.cudagraph_mode)

    with open_resource_pool():
        result = run_decode_stall_benchmark(
            model_config,
            device,
            context_tokens=args.context_tokens,
            block_size=args.block_size,
            attention_backend=attention_backend,
            cudagraph_mode=cudagraph_mode,
            backends=args.backends,
            warmup=args.warmup,
            repeats=args.repeats,
            seed=args.seed,
            on_progress=print_progress,
        )
    print()
    print(format_decode_stall_table(result))

    payload = build_base_payload(
        device,
        benchmark="kv_offloading_decode_stall",
        model=args.model,
        revision=model_config.revision,
        dtype=args.dtype,
    )
    payload["result"] = result.to_dict()
    write_json_output(args.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
