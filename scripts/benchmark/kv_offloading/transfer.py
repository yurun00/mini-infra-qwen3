#!/usr/bin/env python3
r"""KV Cache Offloading 物理传输带宽微基准脚本（PCIe D2H/H2D 与三后端横评）。

测量 GPU physical block pool 与 Host cpu offload pool 之间的基础传输物理机制：
- 连续块（`contiguous`）与随机打散碎片块（`fragmented`）的块数扫描；
- 三级批量拷贝后端横评（`cu_memcpy_batch` / `triton_batch` / `torch_copy`）；
- 设备端真实传输耗时（`device_ms`）、Host 侧提交开销（`host_submit_ms`）与有效带宽；
- 同字节量单次 1D 连续张量拷贝对照：pinned 硬件上界（`flat_reference`）与同规模
  unpinned Host 内存对照（`unpinned_reference`，仅 CUDA），以及 `CpuPinnedBlockCache`
  整池预分配耗时。

典型运行命令：

    python scripts/benchmark/kv_offloading/transfer.py \
      --dtype bfloat16 --warmup 3 --repeats 10 \
      --output tmp/benchmark/kv-offloading-transfer.local.json
"""

from __future__ import annotations

import argparse
import gc
import random
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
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
    CpuPinnedBlockCache,
    PagedBlockCache,
    TransferBackendKind,
    coalesce_block_pairs,
    create_batch_copy_backend,
)

TransferPatternKind = Literal["contiguous", "fragmented"]

TRANSFER_PATTERNS: tuple[TransferPatternKind, ...] = ("contiguous", "fragmented")
DEFAULT_TRANSFER_BLOCK_COUNTS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)
DEFAULT_OUTPUT_PATH = Path("tmp/benchmark/kv-offloading-transfer.local.json")


@dataclass(frozen=True)
class TransferSweepEntry:
    """单点 `(backend, pattern, num_blocks)` 的 D2H/H2D 带宽与提交耗时分布。"""

    backend: TransferBackendKind
    pattern: TransferPatternKind
    num_blocks: int
    num_bytes: int
    num_coalesced_runs: int
    d2h_device_ms: DistributionStats
    d2h_host_submit_ms: DistributionStats
    d2h_gb_per_s: float
    h2d_device_ms: DistributionStats
    h2d_host_submit_ms: DistributionStats
    h2d_gb_per_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "pattern": self.pattern,
            "num_blocks": self.num_blocks,
            "num_bytes": self.num_bytes,
            "num_coalesced_runs": self.num_coalesced_runs,
            "d2h_device_ms": self.d2h_device_ms.to_dict(),
            "d2h_host_submit_ms": self.d2h_host_submit_ms.to_dict(),
            "d2h_gb_per_s": self.d2h_gb_per_s,
            "h2d_device_ms": self.h2d_device_ms.to_dict(),
            "h2d_host_submit_ms": self.h2d_host_submit_ms.to_dict(),
            "h2d_gb_per_s": self.h2d_gb_per_s,
        }


@dataclass(frozen=True)
class FlatCopyReference:
    """单次 1D 连续大拷贝对照（pinned 硬件上界或同规模 unpinned Host 内存对照）。"""

    num_blocks: int
    num_bytes: int
    is_pinned: bool
    d2h_device_ms: DistributionStats
    h2d_device_ms: DistributionStats
    d2h_gb_per_s: float
    h2d_gb_per_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_blocks": self.num_blocks,
            "num_bytes": self.num_bytes,
            "is_pinned": self.is_pinned,
            "d2h_device_ms": self.d2h_device_ms.to_dict(),
            "h2d_device_ms": self.h2d_device_ms.to_dict(),
            "d2h_gb_per_s": self.d2h_gb_per_s,
            "h2d_gb_per_s": self.h2d_gb_per_s,
        }


@dataclass(frozen=True)
class PinnedAllocationStats:
    """`CpuPinnedBlockCache` 整池冷预分配（绕过 CachingHostAllocator）墙钟耗时分布。"""

    num_blocks: int
    num_bytes: int
    is_pinned: bool
    wall_ms: DistributionStats

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_blocks": self.num_blocks,
            "num_bytes": self.num_bytes,
            "is_pinned": self.is_pinned,
            "wall_ms": self.wall_ms.to_dict(),
        }


@dataclass(frozen=True)
class TransferBenchmarkResult:
    """KV Cache Offloading 传输带宽微基准完整结果。"""

    device: str
    dtype: str
    block_size: int
    bytes_per_block: int
    max_blocks: int
    warmup: int
    repeats: int
    backends: tuple[TransferBackendKind, ...]
    patterns: tuple[TransferPatternKind, ...]
    sweep: tuple[TransferSweepEntry, ...]
    flat_reference: FlatCopyReference
    unpinned_reference: FlatCopyReference | None
    pinned_allocation: PinnedAllocationStats

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "device": self.device,
                "dtype": self.dtype,
                "block_size": self.block_size,
                "bytes_per_block": self.bytes_per_block,
                "max_blocks": self.max_blocks,
                "warmup": self.warmup,
                "repeats": self.repeats,
                "backends": list(self.backends),
                "patterns": list(self.patterns),
            },
            "sweep": [entry.to_dict() for entry in self.sweep],
            "flat_reference": self.flat_reference.to_dict(),
            "unpinned_reference": (
                self.unpinned_reference.to_dict()
                if self.unpinned_reference is not None
                else None
            ),
            "pinned_allocation": self.pinned_allocation.to_dict(),
        }


def _gb_per_s(num_bytes: int, elapsed_ms: float) -> float:
    """按 SI 口径计算有效带宽（GB/s = bytes / (ms * 1e6)）。"""
    return num_bytes / (elapsed_ms * 1e6) if elapsed_ms > 0.0 else 0.0


def _make_block_pair_ids(
    count: int,
    max_blocks: int,
    pattern: TransferPatternKind,
    *,
    seed: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """生成指定模式的 `(gpu_block_ids, cpu_block_ids)`（GPU 避开 null block 0）。"""
    if pattern == "contiguous":
        return tuple(range(1, count + 1)), tuple(range(count))

    # fragmented：确定性打乱 GPU 与 CPU 块号，模拟碎片化 Paged block table
    rng = random.Random(seed + count * 997)
    gpu_pool = list(range(1, max_blocks + 1))
    cpu_pool = list(range(max_blocks))
    rng.shuffle(gpu_pool)
    rng.shuffle(cpu_pool)
    return tuple(gpu_pool[:count]), tuple(cpu_pool[:count])


def _measure_copy_op(
    op: Callable[[], object],
    *,
    device: torch.device,
    stream: torch.cuda.Stream | None,
    warmup: int,
    repeats: int,
) -> tuple[DistributionStats, DistributionStats]:
    """测量单向拷贝操作的 `(device_ms, host_submit_ms)` 统计分布。"""
    is_cuda = device.type == "cuda"
    for _ in range(warmup):
        op()
    if is_cuda:
        assert stream is not None
        stream.synchronize()

    device_samples: list[float] = []
    submit_samples: list[float] = []
    if is_cuda:
        assert stream is not None
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        for _ in range(repeats):
            stream.synchronize()
            start_evt.record(stream)
            t0 = time.perf_counter()
            op()
            submit_ms = (time.perf_counter() - t0) * 1000.0
            end_evt.record(stream)
            end_evt.synchronize()
            device_samples.append(start_evt.elapsed_time(end_evt))
            submit_samples.append(submit_ms)
    else:
        for _ in range(repeats):
            t0 = time.perf_counter()
            op()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            device_samples.append(elapsed_ms)
            submit_samples.append(elapsed_ms)

    return (
        DistributionStats.from_samples(device_samples),
        DistributionStats.from_samples(submit_samples),
    )


def _measure_flat_copy(
    num_elements: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    stream: torch.cuda.Stream | None,
    num_blocks: int,
    bytes_per_block: int,
    is_pinned: bool,
    warmup: int,
    repeats: int,
) -> FlatCopyReference:
    """测量同等总字节数的单次 1D 连续张量拷贝（pinned 硬件上界或 unpinned 对照）。"""
    is_cuda = device.type == "cuda"
    gpu_flat = torch.zeros(num_elements, dtype=dtype, device=device)
    cpu_flat = torch.zeros(num_elements, dtype=dtype, device="cpu", pin_memory=is_pinned)
    try:
        stream_ctx = torch.cuda.stream(stream) if is_cuda else nullcontext()
        with stream_ctx:
            d2h_stats, _ = _measure_copy_op(
                partial(cpu_flat.copy_, gpu_flat, non_blocking=is_cuda),
                device=device,
                stream=stream,
                warmup=warmup,
                repeats=repeats,
            )
            h2d_stats, _ = _measure_copy_op(
                partial(gpu_flat.copy_, cpu_flat, non_blocking=is_cuda),
                device=device,
                stream=stream,
                warmup=warmup,
                repeats=repeats,
            )

        num_bytes = num_blocks * bytes_per_block
        return FlatCopyReference(
            num_blocks=num_blocks,
            num_bytes=num_bytes,
            is_pinned=is_pinned,
            d2h_device_ms=d2h_stats,
            h2d_device_ms=h2d_stats,
            d2h_gb_per_s=_gb_per_s(num_bytes, d2h_stats.median),
            h2d_gb_per_s=_gb_per_s(num_bytes, h2d_stats.median),
        )
    finally:
        del gpu_flat, cpu_flat


@torch.inference_mode()
def run_transfer_benchmark(
    arch_config: Qwen3Config,
    device: torch.device | str,
    dtype: torch.dtype,
    *,
    block_size: int = 16,
    block_counts: Sequence[int] = DEFAULT_TRANSFER_BLOCK_COUNTS,
    max_blocks: int = 256,
    backends: Sequence[TransferBackendKind] | None = None,
    patterns: Sequence[TransferPatternKind] = TRANSFER_PATTERNS,
    warmup: int = 3,
    repeats: int = 10,
    allocation_repeats: int = 3,
    seed: int = 12,
    on_progress: ProgressCallback | None = None,
) -> TransferBenchmarkResult:
    """运行 PCIe 带宽、三后端横评、碎片块、flat pinned/unpinned 对照与预分配微基准。"""
    if block_size < 1:
        raise ValueError(f"block_size 必须 >= 1，实际为 {block_size}")
    if max_blocks < 1:
        raise ValueError(f"max_blocks 必须 >= 1，实际为 {max_blocks}")
    if warmup < 0:
        raise ValueError(f"warmup 不能小于 0，实际为 {warmup}")
    if repeats < 1:
        raise ValueError(f"repeats 必须 >= 1，实际为 {repeats}")
    if allocation_repeats < 1:
        raise ValueError(f"allocation_repeats 必须 >= 1，实际为 {allocation_repeats}")
    valid_counts = tuple(c for c in block_counts if 1 <= c <= max_blocks)
    if not valid_counts:
        raise ValueError(
            f"block_counts 在 [1, {max_blocks}] 内无有效取值: {list(block_counts)}"
        )
    for pattern in patterns:
        if pattern not in TRANSFER_PATTERNS:
            raise ValueError(f"未知传输模式 {pattern!r}，可选: {list(TRANSFER_PATTERNS)}")

    resolved_device = resolve_device(device)
    is_cuda = resolved_device.type == "cuda"
    resolved_backends = resolve_available_backends(resolved_device, backends)
    pattern_tuple = tuple(dict.fromkeys(patterns))

    emit_progress(
        on_progress,
        f"[transfer] 初始化 GPU/CPU KV Cache "
        f"(max_blocks={max_blocks}, block_size={block_size})...",
    )
    gpu_cache = PagedBlockCache(
        num_layers=arch_config.num_hidden_layers,
        num_blocks=max_blocks + 1,
        block_size=block_size,
        num_kv_heads=arch_config.num_key_value_heads,
        head_dim=arch_config.head_dim,
        dtype=dtype,
        device=resolved_device,
    )
    cpu_cache = CpuPinnedBlockCache(
        num_layers=arch_config.num_hidden_layers,
        num_cpu_blocks=max_blocks,
        block_size=block_size,
        num_kv_heads=arch_config.num_key_value_heads,
        head_dim=arch_config.head_dim,
        dtype=dtype,
        is_pinned=is_cuda,
    )
    bytes_per_block = cpu_cache.bytes_per_block
    fill_cache_deterministic(gpu_cache, cpu_cache, seed=seed)

    copy_stream = torch.cuda.Stream(device=resolved_device) if is_cuda else None
    sweep_entries: list[TransferSweepEntry] = []
    total_sweeps = len(resolved_backends) * len(pattern_tuple)
    sweep_number = 0
    try:
        for backend_name in resolved_backends:
            backend = create_batch_copy_backend(
                gpu_cache, cpu_cache, preferred_backend=backend_name
            )
            try:
                for pattern in pattern_tuple:
                    sweep_number += 1
                    emit_progress(
                        on_progress,
                        f"[transfer] [{sweep_number}/{total_sweeps}] "
                        f"backend={backend_name}, pattern={pattern} "
                        f"({len(valid_counts)} 档块数)...",
                    )
                    for count in valid_counts:
                        gpu_ids, cpu_ids = _make_block_pair_ids(
                            count, max_blocks, pattern, seed=seed
                        )
                        num_runs = len(coalesce_block_pairs(gpu_ids, cpu_ids))
                        d2h_dev, d2h_sub = _measure_copy_op(
                            partial(
                                backend.copy_blocks,
                                gpu_ids,
                                cpu_ids,
                                is_h2d=False,
                                stream=copy_stream,
                            ),
                            device=resolved_device,
                            stream=copy_stream,
                            warmup=warmup,
                            repeats=repeats,
                        )
                        h2d_dev, h2d_sub = _measure_copy_op(
                            partial(
                                backend.copy_blocks,
                                cpu_ids,
                                gpu_ids,
                                is_h2d=True,
                                stream=copy_stream,
                            ),
                            device=resolved_device,
                            stream=copy_stream,
                            warmup=warmup,
                            repeats=repeats,
                        )
                        moved_bytes = count * bytes_per_block
                        sweep_entries.append(
                            TransferSweepEntry(
                                backend=backend_name,
                                pattern=pattern,
                                num_blocks=count,
                                num_bytes=moved_bytes,
                                num_coalesced_runs=num_runs,
                                d2h_device_ms=d2h_dev,
                                d2h_host_submit_ms=d2h_sub,
                                d2h_gb_per_s=_gb_per_s(moved_bytes, d2h_dev.median),
                                h2d_device_ms=h2d_dev,
                                h2d_host_submit_ms=h2d_sub,
                                h2d_gb_per_s=_gb_per_s(moved_bytes, h2d_dev.median),
                            )
                        )
            finally:
                backend.close()
    finally:
        # 释放大缓存后再测 flat pinned/unpinned 拷贝与预分配，避免同时占用双倍内存
        del gpu_cache, cpu_cache
        if is_cuda:
            torch.cuda.empty_cache()

    emit_progress(
        on_progress,
        f"[transfer] 测量 flat 连续张量上界 (blocks={max_blocks})...",
    )
    total_elements = (max_blocks * bytes_per_block) // dtype.itemsize
    flat_ref = _measure_flat_copy(
        total_elements,
        dtype,
        resolved_device,
        stream=copy_stream,
        num_blocks=max_blocks,
        bytes_per_block=bytes_per_block,
        is_pinned=is_cuda,
        warmup=warmup,
        repeats=repeats,
    )

    # 与 flat_reference 同规模、同单次 1D 连续拷贝，仅将 pin_memory 设为 False，
    # 单变量定量对照 PCIe 物理层 pinned vs unpinned 带宽差距（仅 CUDA）。
    unpinned_ref: FlatCopyReference | None = None
    if is_cuda:
        emit_progress(
            on_progress,
            f"[transfer] 测量 flat unpinned 对照 (blocks={max_blocks})...",
        )
        unpinned_ref = _measure_flat_copy(
            total_elements,
            dtype,
            resolved_device,
            stream=copy_stream,
            num_blocks=max_blocks,
            bytes_per_block=bytes_per_block,
            is_pinned=False,
            warmup=warmup,
            repeats=repeats,
        )

    emit_progress(
        on_progress,
        f"[transfer] 测量真实冷预分配耗时 "
        f"(blocks={max_blocks}, repeats={allocation_repeats})...",
    )
    alloc_samples: list[float] = []
    for _ in range(allocation_repeats):
        # 清空 PyTorch CachingHostAllocator 缓存，避免复用前序已锁定的 Host 内存而只测到
        # memset(0)；确保每轮均测量真实冷 cudaHostAlloc（OS 页锁定 + DMA 映射 + 零初始化）
        if is_cuda:
            gc.collect()
            torch.accelerator.empty_host_cache()
        synchronize(resolved_device)
        t0 = time.perf_counter()
        probe = CpuPinnedBlockCache(
            num_layers=arch_config.num_hidden_layers,
            num_cpu_blocks=max_blocks,
            block_size=block_size,
            num_kv_heads=arch_config.num_key_value_heads,
            head_dim=arch_config.head_dim,
            dtype=dtype,
            is_pinned=is_cuda,
        )
        alloc_samples.append((time.perf_counter() - t0) * 1000.0)
        del probe
    if is_cuda:
        gc.collect()
        torch.accelerator.empty_host_cache()

    return TransferBenchmarkResult(
        device=str(resolved_device),
        dtype=str(dtype).removeprefix("torch."),
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        max_blocks=max_blocks,
        warmup=warmup,
        repeats=repeats,
        backends=resolved_backends,
        patterns=pattern_tuple,
        sweep=tuple(sweep_entries),
        flat_reference=flat_ref,
        unpinned_reference=unpinned_ref,
        pinned_allocation=PinnedAllocationStats(
            num_blocks=max_blocks,
            num_bytes=max_blocks * bytes_per_block,
            is_pinned=is_cuda,
            wall_ms=DistributionStats.from_samples(alloc_samples),
        ),
    )


def format_transfer_table(result: TransferBenchmarkResult) -> str:
    """将传输带宽微基准结果格式化为终端表格。"""
    lines = [
        f"KV Offloading Transfer Microbenchmark "
        f"(device={result.device}, dtype={result.dtype}, block_size={result.block_size}, "
        f"block={result.bytes_per_block / 2**20:.2f} MiB, "
        f"warmup={result.warmup}, repeats={result.repeats})",
    ]
    headers = [
        "backend",
        "pattern",
        "blocks",
        "runs",
        "MiB",
        "D2H_med_ms",
        "D2H_sub_ms",
        "D2H_GB/s",
        "H2D_med_ms",
        "H2D_sub_ms",
        "H2D_GB/s",
    ]
    rows = [
        [
            e.backend,
            e.pattern,
            str(e.num_blocks),
            str(e.num_coalesced_runs),
            f"{e.num_bytes / 2**20:.2f}",
            f"{e.d2h_device_ms.median:.3f}",
            f"{e.d2h_host_submit_ms.median:.3f}",
            f"{e.d2h_gb_per_s:.2f}",
            f"{e.h2d_device_ms.median:.3f}",
            f"{e.h2d_host_submit_ms.median:.3f}",
            f"{e.h2d_gb_per_s:.2f}",
        ]
        for e in result.sweep
    ]
    lines.extend(render_table(headers, rows, left_aligned_cols=frozenset({0, 1})))
    flat = result.flat_reference
    flat_kind = "pinned" if flat.is_pinned else "host"
    lines.append(
        f"  Flat upper bound ({flat.num_blocks} blocks / {flat.num_bytes / 2**20:.1f} MiB, "
        f"{flat_kind}): "
        f"D2H {flat.d2h_device_ms.median:.3f} ms ({flat.d2h_gb_per_s:.2f} GB/s), "
        f"H2D {flat.h2d_device_ms.median:.3f} ms ({flat.h2d_gb_per_s:.2f} GB/s)"
    )
    if result.unpinned_reference is not None:
        unpinned = result.unpinned_reference
        lines.append(
            f"  Flat unpinned ({unpinned.num_blocks} blocks / "
            f"{unpinned.num_bytes / 2**20:.1f} MiB): "
            f"D2H {unpinned.d2h_device_ms.median:.3f} ms ({unpinned.d2h_gb_per_s:.2f} GB/s), "
            f"H2D {unpinned.h2d_device_ms.median:.3f} ms ({unpinned.h2d_gb_per_s:.2f} GB/s)"
        )
    alloc = result.pinned_allocation
    kind = "cold pinned" if alloc.is_pinned else "host"
    lines.append(
        f"  Pre-allocation ({alloc.num_blocks} blocks / {alloc.num_bytes / 2**20:.1f} MiB, "
        f"{kind}): median {alloc.wall_ms.median:.1f} ms (p95 {alloc.wall_ms.p95:.1f} ms)"
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KV Cache Offloading 物理传输带宽微基准（PCIe D2H/H2D 与三后端横评）"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--dtype",
        choices=list(DTYPE_MAP),
        default="bfloat16",
        help="缓存数据类型（默认: %(default)s）",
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
        default=list(DEFAULT_TRANSFER_BLOCK_COUNTS),
        help="扫描的块数列表（默认: 1 2 4 8 16 32 64 128 256）",
    )
    parser.add_argument(
        "--max-blocks",
        type=int,
        default=256,
        help="physical block pool / cpu offload pool 容量上限（默认: %(default)s）",
    )
    parser.add_argument(
        "--patterns",
        nargs="+",
        choices=list(TRANSFER_PATTERNS),
        default=list(TRANSFER_PATTERNS),
        help="块访问模式（默认: contiguous fragmented）",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--allocation-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=12)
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

    print_progress(f"[transfer] 解析模型配置 {args.model} (dtype={args.dtype})...")
    model_config = ModelConfig.from_pretrained(
        args.model, revision=args.revision, dtype=args.dtype
    )
    result = run_transfer_benchmark(
        model_config.arch_config,
        device,
        DTYPE_MAP[args.dtype],
        block_size=args.block_size,
        block_counts=args.block_counts,
        max_blocks=args.max_blocks,
        backends=args.backends,
        patterns=args.patterns,
        warmup=args.warmup,
        repeats=args.repeats,
        allocation_repeats=args.allocation_repeats,
        seed=args.seed,
        on_progress=print_progress,
    )
    print()
    print(format_transfer_table(result))

    payload = build_base_payload(
        device,
        benchmark="kv_offloading_transfer",
        model=args.model,
        revision=model_config.revision,
        dtype=args.dtype,
    )
    payload["result"] = result.to_dict()
    write_json_output(args.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
