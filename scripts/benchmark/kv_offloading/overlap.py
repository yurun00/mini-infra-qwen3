#!/usr/bin/env python3
r"""KV Cache Offloading 计算-传输重叠与 SM 竞争微基准脚本（仅 CUDA）。

以受控合成 GEMM（`matrix_size^2 x compute_repeats`）模拟 GPU 计算窗口，在独立
CUDA Stream 上并发执行单向（`d2h` / `h2d`）或全双工双向（`bidirectional`）KV 块
拷贝，横评三类批量拷贝后端：
- `cu_memcpy_batch`（硬件 Copy Engine 独立 DMA，零 SM 竞争，接近 100% 重叠）；
- `triton_batch`（SM 内核搬运，与 GEMM 竞争 SM 计算资源）；
- `torch_copy`（逐层逐 run PyTorch 拷贝）。

报告 `overlap_efficiency`、`concurrent_vs_serial_speedup`、`copy_slowdown` 与
`compute_slowdown`。

典型运行命令：

    python scripts/benchmark/kv_offloading/overlap.py \
      --dtype bfloat16 --block-counts 16 64 128 --warmup 3 --repeats 10 \
      --output tmp/benchmark/kv-offloading-overlap.local.json
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from _common import (
    DTYPE_MAP,
    ProgressCallback,
    build_base_payload,
    emit_progress,
    fill_cache_deterministic,
    print_progress,
    render_table,
    resolve_available_backends,
    set_seed,
    write_json_output,
)

from mini_infra.bench.env import require_cuda
from mini_infra.bench.stats import DistributionStats
from mini_infra.device import resolve_device, synchronize
from mini_infra.model import DEFAULT_MODEL_ID, ModelConfig, Qwen3Config
from mini_infra.worker import (
    TRANSFER_BACKEND_KINDS,
    BatchCopyBackend,
    CpuPinnedBlockCache,
    PagedBlockCache,
    TransferBackendKind,
    create_batch_copy_backend,
)

OverlapDirectionKind = Literal["d2h", "h2d", "bidirectional"]

OVERLAP_DIRECTIONS: tuple[OverlapDirectionKind, ...] = ("d2h", "h2d", "bidirectional")
DEFAULT_OVERLAP_BLOCK_COUNTS: tuple[int, ...] = (16, 64, 128)
DEFAULT_OUTPUT_PATH = Path("tmp/benchmark/kv-offloading-overlap.local.json")


@dataclass(frozen=True)
class GemmOverlapEntry:
    """合成 GEMM 与单向/双向 KV 传输的串行 vs 并发重叠测量项。"""

    backend: TransferBackendKind
    direction: OverlapDirectionKind
    num_blocks: int
    total_moved_bytes: int
    copy_alone_ms: DistributionStats
    compute_alone_ms: DistributionStats
    serial_ms: DistributionStats
    concurrent_ms: DistributionStats
    copy_during_concurrency_ms: DistributionStats
    compute_during_concurrency_ms: DistributionStats
    overlap_efficiency: float
    concurrent_vs_serial_speedup: float
    copy_slowdown: float
    compute_slowdown: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "direction": self.direction,
            "num_blocks": self.num_blocks,
            "total_moved_bytes": self.total_moved_bytes,
            "copy_alone_ms": self.copy_alone_ms.to_dict(),
            "compute_alone_ms": self.compute_alone_ms.to_dict(),
            "serial_ms": self.serial_ms.to_dict(),
            "concurrent_ms": self.concurrent_ms.to_dict(),
            "copy_during_concurrency_ms": self.copy_during_concurrency_ms.to_dict(),
            "compute_during_concurrency_ms": (
                self.compute_during_concurrency_ms.to_dict()
            ),
            "overlap_efficiency": self.overlap_efficiency,
            "concurrent_vs_serial_speedup": self.concurrent_vs_serial_speedup,
            "copy_slowdown": self.copy_slowdown,
            "compute_slowdown": self.compute_slowdown,
        }


@dataclass(frozen=True)
class OverlapBenchmarkResult:
    """计算-传输重叠与 SM 竞争微基准完整结果。"""

    device: str
    dtype: str
    block_size: int
    bytes_per_block: int
    matrix_size: int
    compute_repeats: int
    warmup: int
    repeats: int
    backends: tuple[TransferBackendKind, ...]
    directions: tuple[OverlapDirectionKind, ...]
    entries: tuple[GemmOverlapEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "device": self.device,
                "dtype": self.dtype,
                "block_size": self.block_size,
                "bytes_per_block": self.bytes_per_block,
                "matrix_size": self.matrix_size,
                "compute_repeats": self.compute_repeats,
                "warmup": self.warmup,
                "repeats": self.repeats,
                "backends": list(self.backends),
                "directions": list(self.directions),
            },
            "entries": [entry.to_dict() for entry in self.entries],
        }


def _measure_gemm_overlap_case(
    backend: BatchCopyBackend,
    *,
    direction: OverlapDirectionKind,
    num_blocks: int,
    bytes_per_block: int,
    left: torch.Tensor,
    right: torch.Tensor,
    out: torch.Tensor,
    compute_repeats: int,
    device: torch.device,
    compute_stream: torch.cuda.Stream,
    load_stream: torch.cuda.Stream,
    store_stream: torch.cuda.Stream,
    warmup: int,
    repeats: int,
) -> GemmOverlapEntry:
    """测量单组 `(backend, direction, num_blocks)` 与 GEMM 的串行/并发重叠效率。"""
    d2h_gpu = tuple(range(1, num_blocks + 1))
    d2h_cpu = tuple(range(num_blocks))
    if direction == "bidirectional":
        h2d_gpu = tuple(range(num_blocks + 1, 2 * num_blocks + 1))
        h2d_cpu = tuple(range(num_blocks, 2 * num_blocks))
        total_moved_bytes = 2 * num_blocks * bytes_per_block
    else:
        h2d_gpu = d2h_gpu
        h2d_cpu = d2h_cpu
        total_moved_bytes = num_blocks * bytes_per_block

    def _run_compute() -> None:
        with torch.cuda.stream(compute_stream):
            for _ in range(compute_repeats):
                torch.mm(left, right, out=out)

    def _launch_copy_on_compute() -> None:
        # 使用非空 compute_stream（CUDA 13 cuMemcpyBatchAsync 不接受 legacy NULL 流）
        if direction in ("d2h", "bidirectional"):
            backend.copy_blocks(d2h_gpu, d2h_cpu, is_h2d=False, stream=compute_stream)
        if direction in ("h2d", "bidirectional"):
            backend.copy_blocks(h2d_cpu, h2d_gpu, is_h2d=True, stream=compute_stream)

    def _launch_copy_async(
        start_anchor: torch.cuda.Event,
    ) -> tuple[tuple[torch.cuda.Event, ...], torch.cuda.Event]:
        """在独立流发起单向或全双工拷贝，返回 `(start_events, span_end)`。"""
        if direction == "d2h":
            store_stream.wait_event(start_anchor)
            c_start = torch.cuda.Event(enable_timing=True)
            c_end = torch.cuda.Event(enable_timing=True)
            c_start.record(store_stream)
            backend.copy_blocks(d2h_gpu, d2h_cpu, is_h2d=False, stream=store_stream)
            c_end.record(store_stream)
            return (c_start,), c_end
        if direction == "h2d":
            load_stream.wait_event(start_anchor)
            c_start = torch.cuda.Event(enable_timing=True)
            c_end = torch.cuda.Event(enable_timing=True)
            c_start.record(load_stream)
            backend.copy_blocks(h2d_cpu, h2d_gpu, is_h2d=True, stream=load_stream)
            c_end.record(load_stream)
            return (c_start,), c_end

        # bidirectional：双流分别发起不相交物理块的 D2H 与 H2D，汇合到 span_end
        store_stream.wait_event(start_anchor)
        load_stream.wait_event(start_anchor)
        d2h_start = torch.cuda.Event(enable_timing=True)
        h2d_start = torch.cuda.Event(enable_timing=True)
        h2d_end = torch.cuda.Event(enable_timing=False)
        span_end = torch.cuda.Event(enable_timing=True)
        d2h_start.record(store_stream)
        backend.copy_blocks(d2h_gpu, d2h_cpu, is_h2d=False, stream=store_stream)
        h2d_start.record(load_stream)
        backend.copy_blocks(h2d_cpu, h2d_gpu, is_h2d=True, stream=load_stream)
        h2d_end.record(load_stream)
        store_stream.wait_event(h2d_end)
        span_end.record(store_stream)
        return (d2h_start, h2d_start), span_end

    def _run_one_trial() -> tuple[float, float, float, float, float, float]:
        synchronize(device)

        # 1. copy alone
        anchor = torch.cuda.Event(enable_timing=False)
        anchor.record(compute_stream)
        c_starts, c_end = _launch_copy_async(anchor)
        c_end.synchronize()
        copy_alone_ms = max(s.elapsed_time(c_end) for s in c_starts)

        # 2. compute alone
        m_start = torch.cuda.Event(enable_timing=True)
        m_end = torch.cuda.Event(enable_timing=True)
        m_start.record(compute_stream)
        _run_compute()
        m_end.record(compute_stream)
        m_end.synchronize()
        compute_alone_ms = m_start.elapsed_time(m_end)

        # 3. serial on compute stream
        s_start = torch.cuda.Event(enable_timing=True)
        s_end = torch.cuda.Event(enable_timing=True)
        s_start.record(compute_stream)
        _launch_copy_on_compute()
        _run_compute()
        s_end.record(compute_stream)
        s_end.synchronize()
        serial_ms = s_start.elapsed_time(s_end)

        # 4. concurrent: transfer stream(s) + compute stream
        w_start = torch.cuda.Event(enable_timing=True)
        w_end = torch.cuda.Event(enable_timing=True)
        cm_start = torch.cuda.Event(enable_timing=True)
        cm_end = torch.cuda.Event(enable_timing=True)
        w_start.record(compute_stream)
        cc_starts, cc_end = _launch_copy_async(w_start)
        cm_start.record(compute_stream)
        _run_compute()
        cm_end.record(compute_stream)
        compute_stream.wait_event(cc_end)
        w_end.record(compute_stream)
        w_end.synchronize()

        concurrent_ms = w_start.elapsed_time(w_end)
        copy_during_ms = max(s.elapsed_time(cc_end) for s in cc_starts)
        compute_during_ms = cm_start.elapsed_time(cm_end)
        return (
            copy_alone_ms,
            compute_alone_ms,
            serial_ms,
            concurrent_ms,
            copy_during_ms,
            compute_during_ms,
        )

    for _ in range(warmup):
        _run_one_trial()

    samples = [_run_one_trial() for _ in range(repeats)]
    copy_alone = DistributionStats.from_samples([s[0] for s in samples])
    compute_alone = DistributionStats.from_samples([s[1] for s in samples])
    serial = DistributionStats.from_samples([s[2] for s in samples])
    concurrent = DistributionStats.from_samples([s[3] for s in samples])
    copy_during = DistributionStats.from_samples([s[4] for s in samples])
    compute_during = DistributionStats.from_samples([s[5] for s in samples])

    denom = min(copy_alone.median, compute_alone.median)
    overlap_eff = (
        (copy_alone.median + compute_alone.median - concurrent.median) / denom
        if denom > 0.0
        else 0.0
    )
    speedup = serial.median / concurrent.median if concurrent.median > 0.0 else 0.0
    copy_slow = copy_during.median / copy_alone.median if copy_alone.median > 0.0 else 0.0
    compute_slow = (
        compute_during.median / compute_alone.median
        if compute_alone.median > 0.0
        else 0.0
    )
    return GemmOverlapEntry(
        backend=backend.backend_name,
        direction=direction,
        num_blocks=num_blocks,
        total_moved_bytes=total_moved_bytes,
        copy_alone_ms=copy_alone,
        compute_alone_ms=compute_alone,
        serial_ms=serial,
        concurrent_ms=concurrent,
        copy_during_concurrency_ms=copy_during,
        compute_during_concurrency_ms=compute_during,
        overlap_efficiency=overlap_eff,
        concurrent_vs_serial_speedup=speedup,
        copy_slowdown=copy_slow,
        compute_slowdown=compute_slow,
    )


@torch.inference_mode()
def run_overlap_benchmark(
    arch_config: Qwen3Config,
    device: torch.device | str,
    dtype: torch.dtype,
    *,
    block_size: int = 16,
    block_counts: Sequence[int] = DEFAULT_OVERLAP_BLOCK_COUNTS,
    directions: Sequence[OverlapDirectionKind] = OVERLAP_DIRECTIONS,
    backends: Sequence[TransferBackendKind] | None = None,
    matrix_size: int = 2048,
    compute_repeats: int = 16,
    warmup: int = 3,
    repeats: int = 10,
    seed: int = 13,
    on_progress: ProgressCallback | None = None,
) -> OverlapBenchmarkResult:
    """运行合成 GEMM 与单向/双向 KV 块拷贝的计算-传输重叠微基准（仅 CUDA）。"""
    resolved_device = resolve_device(device)
    if resolved_device.type != "cuda":
        raise ValueError(f"overlap 微基准仅支持 CUDA 设备，实际为 {resolved_device}")
    if block_size < 1:
        raise ValueError(f"block_size 必须 >= 1，实际为 {block_size}")
    if matrix_size < 1 or compute_repeats < 1:
        raise ValueError("matrix_size 与 compute_repeats 必须 >= 1")
    if warmup < 0:
        raise ValueError(f"warmup 不能小于 0，实际为 {warmup}")
    if repeats < 1:
        raise ValueError(f"repeats 必须 >= 1，实际为 {repeats}")
    block_tuple = tuple(int(b) for b in block_counts)
    if not block_tuple or any(b < 1 for b in block_tuple):
        raise ValueError(f"block_counts 必须非空且每项 >= 1: {list(block_counts)}")
    direction_tuple = tuple(dict.fromkeys(directions))
    if not direction_tuple or any(d not in OVERLAP_DIRECTIONS for d in direction_tuple):
        raise ValueError(
            f"directions 必须来自 {list(OVERLAP_DIRECTIONS)}，实际为 {list(directions)}"
        )

    resolved_backends = resolve_available_backends(resolved_device, backends)
    max_needed_blocks = max(block_tuple) * (
        2 if "bidirectional" in direction_tuple else 1
    )
    emit_progress(
        on_progress,
        f"[overlap] 初始化 GPU/CPU KV Cache 与 GEMM 矩阵 "
        f"(max_blocks={max_needed_blocks}, GEMM={matrix_size}^2 x {compute_repeats})...",
    )
    gpu_cache = PagedBlockCache(
        num_layers=arch_config.num_hidden_layers,
        num_blocks=max_needed_blocks + 1,
        block_size=block_size,
        num_kv_heads=arch_config.num_key_value_heads,
        head_dim=arch_config.head_dim,
        dtype=dtype,
        device=resolved_device,
    )
    cpu_cache = CpuPinnedBlockCache(
        num_layers=arch_config.num_hidden_layers,
        num_cpu_blocks=max_needed_blocks,
        block_size=block_size,
        num_kv_heads=arch_config.num_key_value_heads,
        head_dim=arch_config.head_dim,
        dtype=dtype,
        is_pinned=True,
    )
    bytes_per_block = cpu_cache.bytes_per_block
    fill_cache_deterministic(gpu_cache, cpu_cache, seed=seed)

    left = torch.randn((matrix_size, matrix_size), dtype=dtype, device=resolved_device)
    right = torch.randn_like(left)
    out = torch.empty_like(left)
    compute_stream = torch.cuda.Stream(device=resolved_device)
    load_stream = torch.cuda.Stream(device=resolved_device)
    store_stream = torch.cuda.Stream(device=resolved_device)

    entries: list[GemmOverlapEntry] = []
    total_steps = len(resolved_backends) * len(block_tuple)
    step_number = 0
    dirs_label = ",".join(direction_tuple)
    try:
        for backend_name in resolved_backends:
            copy_backend = create_batch_copy_backend(
                gpu_cache, cpu_cache, preferred_backend=backend_name
            )
            try:
                for num_blocks in block_tuple:
                    step_number += 1
                    emit_progress(
                        on_progress,
                        f"[overlap] [{step_number}/{total_steps}] "
                        f"backend={backend_name}, blocks={num_blocks}, "
                        f"dirs={dirs_label}...",
                    )
                    for direction in direction_tuple:
                        entries.append(
                            _measure_gemm_overlap_case(
                                copy_backend,
                                direction=direction,
                                num_blocks=num_blocks,
                                bytes_per_block=bytes_per_block,
                                left=left,
                                right=right,
                                out=out,
                                compute_repeats=compute_repeats,
                                device=resolved_device,
                                compute_stream=compute_stream,
                                load_stream=load_stream,
                                store_stream=store_stream,
                                warmup=warmup,
                                repeats=repeats,
                            )
                        )
            finally:
                copy_backend.close()
    finally:
        del gpu_cache, cpu_cache, left, right, out
        torch.cuda.empty_cache()

    return OverlapBenchmarkResult(
        device=str(resolved_device),
        dtype=str(dtype).removeprefix("torch."),
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        matrix_size=matrix_size,
        compute_repeats=compute_repeats,
        warmup=warmup,
        repeats=repeats,
        backends=resolved_backends,
        directions=direction_tuple,
        entries=tuple(entries),
    )


def format_overlap_table(result: OverlapBenchmarkResult) -> str:
    """将计算-传输重叠微基准结果格式化为终端表格。"""
    lines = [
        f"KV Offloading Compute-Transfer Overlap Microbenchmark "
        f"(device={result.device}, dtype={result.dtype}, GEMM={result.matrix_size}^2 x "
        f"{result.compute_repeats}, warmup={result.warmup}, repeats={result.repeats})",
    ]
    headers = [
        "backend",
        "dir",
        "blocks",
        "copy_ms",
        "gemm_ms",
        "serial_ms",
        "conc_ms",
        "speedup",
        "ovlp_eff",
        "copy_slw",
        "gemm_slw",
    ]
    rows = [
        [
            e.backend,
            e.direction,
            str(e.num_blocks),
            f"{e.copy_alone_ms.median:.2f}",
            f"{e.compute_alone_ms.median:.2f}",
            f"{e.serial_ms.median:.2f}",
            f"{e.concurrent_ms.median:.2f}",
            f"{e.concurrent_vs_serial_speedup:.2f}x",
            f"{e.overlap_efficiency * 100:.1f}%",
            f"{e.copy_slowdown:.2f}x",
            f"{e.compute_slowdown:.2f}x",
        ]
        for e in result.entries
    ]
    lines.extend(render_table(headers, rows, left_aligned_cols=frozenset({0, 1})))
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KV Cache Offloading 计算-传输重叠与 SM 竞争微基准（仅 CUDA）"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--dtype",
        choices=list(DTYPE_MAP),
        default="bfloat16",
        help="矩阵与缓存数据类型（默认: %(default)s）",
    )
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=list(TRANSFER_BACKEND_KINDS),
        default=None,
        help="显式指定参与对比的批量拷贝后端列表（默认自动探测当前设备全部可用后端）",
    )
    parser.add_argument(
        "--block-counts",
        nargs="+",
        type=int,
        default=list(DEFAULT_OVERLAP_BLOCK_COUNTS),
        help="扫描的块数列表（默认: 16 64 128）",
    )
    parser.add_argument(
        "--directions",
        nargs="+",
        choices=list(OVERLAP_DIRECTIONS),
        default=list(OVERLAP_DIRECTIONS),
        help="传输方向（默认: d2h h2d bidirectional）",
    )
    parser.add_argument("--matrix-size", type=int, default=2048)
    parser.add_argument("--compute-repeats", type=int, default=16)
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

    print_progress(f"[overlap] 解析模型配置 {args.model} (dtype={args.dtype})...")
    model_config = ModelConfig.from_pretrained(
        args.model, revision=args.revision, dtype=args.dtype
    )
    result = run_overlap_benchmark(
        model_config.arch_config,
        device,
        DTYPE_MAP[args.dtype],
        block_size=args.block_size,
        block_counts=args.block_counts,
        directions=args.directions,
        backends=args.backends,
        matrix_size=args.matrix_size,
        compute_repeats=args.compute_repeats,
        warmup=args.warmup,
        repeats=args.repeats,
        seed=args.seed,
        on_progress=print_progress,
    )
    print()
    print(format_overlap_table(result))

    payload = build_base_payload(
        device,
        benchmark="kv_offloading_overlap",
        model=args.model,
        revision=model_config.revision,
        dtype=args.dtype,
    )
    payload["result"] = result.to_dict()
    write_json_output(args.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
