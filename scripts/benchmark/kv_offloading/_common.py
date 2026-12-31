"""KV Cache Offloading 物理层微基准共享辅助模块（供同目录独立脚本复用）。"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from mini_infra.bench.env import git_info, gpu_info
from mini_infra.device import synchronize
from mini_infra.worker import (
    CpuPinnedBlockCache,
    PagedBlockCache,
    TransferBackendKind,
    available_batch_copy_backends,
)

DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

ProgressCallback = Callable[[str], None]


def print_progress(message: str) -> None:
    """即时打印基准执行进度（`flush=True` 避免标准输出缓冲延迟）。"""
    print(message, flush=True)


def emit_progress(
    on_progress: ProgressCallback | None,
    message: str,
) -> None:
    """若提供进度回调则发射一条进度消息。"""
    if on_progress is not None:
        on_progress(message)


def resolve_available_backends(
    device: torch.device,
    requested: Sequence[TransferBackendKind] | None,
) -> tuple[TransferBackendKind, ...]:
    """解析目标设备实际可用的批量拷贝后端列表（显式请求项不可用时直接报错）。"""
    available = available_batch_copy_backends(device)
    if requested is None:
        return available
    resolved = tuple(dict.fromkeys(requested))
    if not resolved:
        raise ValueError("requested 后端列表不能为空")
    unavailable = [b for b in resolved if b not in available]
    if unavailable:
        raise ValueError(
            f"拷贝后端 {unavailable} 在设备 {device} 上不可用，可用: {list(available)}"
        )
    return resolved


def fill_cache_deterministic(
    gpu_cache: PagedBlockCache,
    cpu_cache: CpuPinnedBlockCache,
    *,
    seed: int,
) -> None:
    """用确定性有限随机值初始化 1:1 对等的两级微基准缓存，保持 GPU null block 0 为零。"""
    num_gpu_usable_blocks = gpu_cache.spec.num_blocks - 1
    num_cpu_blocks = cpu_cache.spec.num_blocks
    if num_gpu_usable_blocks != num_cpu_blocks:
        raise ValueError(
            "fill_cache_deterministic 仅用于 1:1 对等微基准池（GPU 有效块数须等于 "
            f"CPU 块数）：gpu={num_gpu_usable_blocks} != cpu={num_cpu_blocks}"
        )
    device = gpu_cache.kv_pools[0][0].device
    dtype = gpu_cache.kv_pools[0][0].dtype
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for (gpu_k, gpu_v), (cpu_k, cpu_v) in zip(gpu_cache.kv_pools, cpu_cache.kv_pools):
        src_k = torch.randn(cpu_k.shape, generator=gen, dtype=torch.float32).to(dtype)
        src_v = torch.randn(cpu_v.shape, generator=gen, dtype=torch.float32).to(dtype)
        gpu_k[1:].copy_(src_k.to(device))
        gpu_v[1:].copy_(src_v.to(device))
        cpu_k.copy_(src_k)
        cpu_v.copy_(src_v)
    synchronize(device)


def render_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    left_aligned_cols: frozenset[int] = frozenset(),
) -> list[str]:
    """将表头与行数据渲染为等宽 ASCII 表格行列表。"""
    widths = [
        max(len(row[col_idx]) for row in [headers, *rows])
        for col_idx in range(len(headers))
    ]

    def _align(cell: str, col_idx: int) -> str:
        return (
            cell.ljust(widths[col_idx])
            if col_idx in left_aligned_cols
            else cell.rjust(widths[col_idx])
        )

    lines = [
        " | ".join(_align(h, idx) for idx, h in enumerate(headers)),
        "-+-".join("-" * w for w in widths),
    ]
    for row in rows:
        lines.append(" | ".join(_align(cell, idx) for idx, cell in enumerate(row)))
    return lines


def set_seed(seed: int) -> None:
    """设置 Python 与 PyTorch 随机种子。"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_base_payload(
    device: torch.device,
    *,
    benchmark: str,
    model: str,
    revision: str | None,
    dtype: str,
) -> dict[str, Any]:
    """构造统一的 JSON 结果头部（git、硬件环境与基准名）。"""
    return {
        "benchmark": benchmark,
        "git": git_info(),
        "environment": {
            **gpu_info(device),
            "model": model,
            "revision": revision,
            "dtype": dtype,
        },
    }


def write_json_output(output_path: Path, payload: dict[str, Any]) -> None:
    """将基准结果写入指定 JSON 路径并打印提示。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n结果已写入 {output_path}")
