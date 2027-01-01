#!/usr/bin/env python3
r"""KV Cache Offloading 上下文恢复曲线与交叉点微基准脚本（L2 恢复 vs GPU 重算）。

通过真实 `EngineCore` 在 100% 挤出 GPU L1 后执行受控 4 请求恢复场景，扫描上下文长度
（默认 `256..4096`），对比三种策略：
1. `recompute_only`：关闭 CPU L2 Offloading，完全依赖 GPU 重算；
2. `l2_sync_load`：启用 CPU L2 Offloading，同步加载全部命中块；
3. `l2_async_load`：启用 CPU L2 Offloading，经 `WAITING_FOR_REMOTE_KVS` 与共存请求
   重叠异步加载。

输出每档长度的恢复延迟、双向 DMA 耗时、隐藏传输占比、加速比与盈亏平衡交叉点。

典型运行命令：

    python scripts/benchmark/kv_offloading/recovery.py \
      --dtype bfloat16 --attention-backend flash --lengths 256 512 1024 2048 4096 \
      --output tmp/benchmark/kv-offloading-recovery.local.json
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
    print_progress,
    render_table,
    set_seed,
    write_json_output,
)

from mini_infra.bench.env import require_cuda
from mini_infra.bench.stats import DistributionStats
from mini_infra.bench.synthetic import make_sequence
from mini_infra.config import (
    ATTENTION_BACKEND_KINDS,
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
from mini_infra.core import Request, make_requests
from mini_infra.device import resolve_device
from mini_infra.engine import create_engine_core
from mini_infra.model import DEFAULT_MODEL_ID, ModelConfig
from mini_infra.worker import (
    TransferBackendKind,
    ensure_resource_pool,
    open_resource_pool,
)

RecoveryModeKind = Literal["recompute_only", "l2_sync_load", "l2_async_load"]

RECOVERY_MODES: tuple[RecoveryModeKind, ...] = (
    "recompute_only",
    "l2_sync_load",
    "l2_async_load",
)
DEFAULT_RECOVERY_LENGTHS: tuple[int, ...] = (256, 512, 1024, 2048, 4096)
DEFAULT_OUTPUT_PATH = Path("tmp/benchmark/kv-offloading-recovery.local.json")


@dataclass(frozen=True)
class RecoveryModeEntry:
    """单个 `(context_tokens, mode)` 的端到端恢复延迟与 Offloading 观测分布。"""

    context_tokens: int
    mode: RecoveryModeKind
    gpu_num_blocks: int
    cpu_num_blocks: int | None
    revisit_l1_hit_tokens: int
    revisit_l2_hit_tokens: int
    makespan_ms: DistributionStats
    revisit_prefill_ms: DistributionStats
    revisit_remote_kv_wait_ms: DistributionStats
    revisit_recovery_ms: DistributionStats
    store_transfer_ms: DistributionStats
    load_transfer_ms: DistributionStats
    store_submit_ms: DistributionStats
    load_submit_ms: DistributionStats
    transfer_wait_ms: DistributionStats
    hidden_transfer_ratio: DistributionStats
    load_gb_per_s: DistributionStats
    num_recomputed_tokens: float
    num_overlapped_steps: float
    transfer_backend: TransferBackendKind | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_tokens": self.context_tokens,
            "mode": self.mode,
            "gpu_num_blocks": self.gpu_num_blocks,
            "cpu_num_blocks": self.cpu_num_blocks,
            "revisit_l1_hit_tokens": self.revisit_l1_hit_tokens,
            "revisit_l2_hit_tokens": self.revisit_l2_hit_tokens,
            "makespan_ms": self.makespan_ms.to_dict(),
            "revisit_prefill_ms": self.revisit_prefill_ms.to_dict(),
            "revisit_remote_kv_wait_ms": self.revisit_remote_kv_wait_ms.to_dict(),
            "revisit_recovery_ms": self.revisit_recovery_ms.to_dict(),
            "store_transfer_ms": self.store_transfer_ms.to_dict(),
            "load_transfer_ms": self.load_transfer_ms.to_dict(),
            "store_submit_ms": self.store_submit_ms.to_dict(),
            "load_submit_ms": self.load_submit_ms.to_dict(),
            "transfer_wait_ms": self.transfer_wait_ms.to_dict(),
            "hidden_transfer_ratio": self.hidden_transfer_ratio.to_dict(),
            "load_gb_per_s": self.load_gb_per_s.to_dict(),
            "num_recomputed_tokens": self.num_recomputed_tokens,
            "num_overlapped_steps": self.num_overlapped_steps,
            "transfer_backend": self.transfer_backend,
        }


@dataclass(frozen=True)
class RecoveryLengthSummary:
    """单个上下文长度下 L2 恢复相对纯重算的加速比汇总。"""

    context_tokens: int
    recompute_recovery_ms: float
    sync_load_recovery_ms: float | None
    async_load_recovery_ms: float | None
    l2_roundtrip_ms: float | None
    sync_load_speedup: float | None
    async_load_speedup: float | None
    recompute_vs_roundtrip_ratio: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_tokens": self.context_tokens,
            "recompute_recovery_ms": self.recompute_recovery_ms,
            "sync_load_recovery_ms": self.sync_load_recovery_ms,
            "async_load_recovery_ms": self.async_load_recovery_ms,
            "l2_roundtrip_ms": self.l2_roundtrip_ms,
            "sync_load_speedup": self.sync_load_speedup,
            "async_load_speedup": self.async_load_speedup,
            "recompute_vs_roundtrip_ratio": self.recompute_vs_roundtrip_ratio,
        }


@dataclass(frozen=True)
class RecoveryBenchmarkResult:
    """上下文恢复曲线微基准完整结果：长度扫描明细与交叉点分析。"""

    device: str
    dtype: str
    block_size: int
    token_budget: int
    attention_backend: AttentionBackendKind
    cudagraph_mode: CudaGraphMode
    lengths: tuple[int, ...]
    modes: tuple[RecoveryModeKind, ...]
    warmup: int
    repeats: int
    entries: tuple[RecoveryModeEntry, ...]
    length_summaries: tuple[RecoveryLengthSummary, ...]
    sync_crossover_tokens: int | None
    async_crossover_tokens: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "device": self.device,
                "dtype": self.dtype,
                "block_size": self.block_size,
                "token_budget": self.token_budget,
                "attention_backend": self.attention_backend,
                "cudagraph_mode": self.cudagraph_mode.value,
                "lengths": list(self.lengths),
                "modes": list(self.modes),
                "warmup": self.warmup,
                "repeats": self.repeats,
            },
            "entries": [entry.to_dict() for entry in self.entries],
            "length_summaries": [s.to_dict() for s in self.length_summaries],
            "sync_crossover_tokens": self.sync_crossover_tokens,
            "async_crossover_tokens": self.async_crossover_tokens,
        }


def _build_recovery_requests(
    context_tokens: int,
    vocab_size: int,
    *,
    block_size: int,
    seed: int,
) -> tuple[list[Request], int, int]:
    """构造 100% 挤出 GPU L1 后经 CPU L2 恢复 `context_tokens` 满前缀的受控 4 请求。

    返回 `(requests, gpu_num_blocks, cpu_num_blocks)`：
    - req 0 (`cold`)：`context_tokens + 1`（写满 `b` 块至 CPU L2，1 步结束）；
    - req 1 (`evictor`)：`(b + 2) * block_size`（占满全部 `b + 2` 个可用 GPU 块，
      100% 挤出 req 0 在 GPU L1 的 cached block）；
    - req 2 (`filler`)：短共存请求（恒占 1 块，令 `running_queue` 非空以便
      `l2_async_load` 走 `WAITING_FOR_REMOTE_KVS` 重叠路径）；
    - req 3 (`revisit`)：与 req 0 共享精确 `context_tokens` 前缀 + 1 私有尾 Token，
      GPU L1 命中恒为 0，CPU L2 命中恒为 `context_tokens`。
    """
    num_prefix_blocks = context_tokens // block_size
    evictor_blocks = num_prefix_blocks + 2
    gpu_num_blocks = 1 + evictor_blocks
    cpu_num_blocks = 2 * num_prefix_blocks + 8

    shared_prefix = make_sequence(
        context_tokens, vocab_size, salt=seed + 1000 + context_tokens
    )
    tok_a = (shared_prefix[-1] + 1) % vocab_size
    tok_b = (shared_prefix[-1] + 2) % vocab_size

    evictor_tokens = make_sequence(
        evictor_blocks * block_size, vocab_size, salt=seed + 2000 + context_tokens
    )
    evictor_tokens[0] = (shared_prefix[0] + 1) % vocab_size

    filler_prompt_len = max(2, block_size // 2)
    filler_max_new_tokens = max(2, block_size - filler_prompt_len + 1)
    filler_tokens = make_sequence(
        filler_prompt_len, vocab_size, salt=seed + 3000 + context_tokens
    )
    filler_tokens[0] = (shared_prefix[0] + 2) % vocab_size

    revisit_max_new_tokens = 2 if block_size >= 2 else 1
    requests = make_requests(
        [
            [*shared_prefix, tok_a],
            evictor_tokens,
            filler_tokens,
            [*shared_prefix, tok_b],
        ],
        [1, 1, filler_max_new_tokens, revisit_max_new_tokens],
    )
    return requests, gpu_num_blocks, cpu_num_blocks


def _make_recovery_engine_config(
    mode: RecoveryModeKind,
    *,
    block_size: int,
    gpu_num_blocks: int,
    cpu_num_blocks: int,
    token_budget: int,
    attention_backend: AttentionBackendKind,
    cudagraph_mode: CudaGraphMode,
) -> EngineConfig:
    offloading_cfg: KVOffloadingConfig | None
    if mode == "recompute_only":
        offloading_cfg = None
    elif mode == "l2_sync_load":
        offloading_cfg = KVOffloadingConfig(
            num_cpu_blocks=cpu_num_blocks,
            sync_load_max_blocks=cpu_num_blocks + 1024,
        )
    else:
        offloading_cfg = KVOffloadingConfig(
            num_cpu_blocks=cpu_num_blocks,
            sync_load_max_blocks=0,
        )
    return EngineConfig(
        kv_cache_config=PagedCacheConfig(
            block_size=block_size,
            num_blocks=gpu_num_blocks,
            is_prefix_caching_enabled=True,
        ),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=2,
            batching_policy=RaggedBatchConfig(token_budget),
        ),
        attention_backend=attention_backend,
        cudagraph_mode=cudagraph_mode,
        kv_offloading_config=offloading_cfg,
    )


@torch.inference_mode()
def run_recovery_benchmark(
    model_config: ModelConfig,
    device: torch.device | str,
    *,
    lengths: Sequence[int] = DEFAULT_RECOVERY_LENGTHS,
    block_size: int = 16,
    token_budget: int = 256,
    attention_backend: AttentionBackendKind = "flash",
    cudagraph_mode: CudaGraphMode | str = CudaGraphMode.NONE,
    modes: Sequence[RecoveryModeKind] = RECOVERY_MODES,
    warmup: int = 1,
    repeats: int = 3,
    seed: int = 12,
    on_progress: ProgressCallback | None = None,
) -> RecoveryBenchmarkResult:
    """运行上下文长度扫描，对比 CPU L2 同步/异步恢复与纯 GPU 重算曲线。"""
    if block_size < 2:
        raise ValueError(f"block_size 必须 >= 2，实际为 {block_size}")
    if warmup < 0:
        raise ValueError(f"warmup 不能小于 0，实际为 {warmup}")
    if repeats < 1:
        raise ValueError(f"repeats 必须 >= 1，实际为 {repeats}")
    length_tuple = tuple(int(length) for length in lengths)
    if not length_tuple or any(
        length < block_size or length % block_size != 0 for length in length_tuple
    ):
        raise ValueError(
            f"lengths 必须非空且每项为 block_size ({block_size}) 的正整数倍: {list(lengths)}"
        )
    mode_tuple = tuple(dict.fromkeys(modes))
    if not mode_tuple or any(m not in RECOVERY_MODES for m in mode_tuple):
        raise ValueError(f"modes 必须来自 {list(RECOVERY_MODES)}，实际为 {list(modes)}")

    resolved_device = resolve_device(device)
    resolved_attn = parse_attention_backend_kind(attention_backend)
    resolved_cg = CudaGraphMode.from_str(cudagraph_mode)
    if resolved_cg is not CudaGraphMode.NONE and resolved_device.type != "cuda":
        raise ValueError(f"cuda graph 仅支持 CUDA 设备，实际为 {resolved_device}")

    min_budget = max(2, block_size // 2 + 1)
    effective_budget = max(token_budget, min_budget)

    entries: list[RecoveryModeEntry] = []
    entry_by_key: dict[tuple[int, RecoveryModeKind], RecoveryModeEntry] = {}
    total_cases = len(length_tuple) * len(mode_tuple)
    case_number = 0

    with ensure_resource_pool():
        for length in length_tuple:
            requests, gpu_num_blocks, cpu_num_blocks = _build_recovery_requests(
                length,
                model_config.vocab_size,
                block_size=block_size,
                seed=seed,
            )
            for mode in mode_tuple:
                case_number += 1
                emit_progress(
                    on_progress,
                    f"[recovery] [{case_number}/{total_cases}] "
                    f"L={length}, mode={mode} "
                    f"(warmup={warmup}, repeats={repeats})...",
                )
                engine_cfg = _make_recovery_engine_config(
                    mode,
                    block_size=block_size,
                    gpu_num_blocks=gpu_num_blocks,
                    cpu_num_blocks=cpu_num_blocks,
                    token_budget=effective_budget,
                    attention_backend=resolved_attn,
                    cudagraph_mode=resolved_cg,
                )
                with create_engine_core(
                    engine_cfg, model_config, resolved_device, requests
                ) as engine:
                    for _ in range(warmup):
                        engine.run(
                            requests,
                            eos_token_id=-1,
                            stop_on_eos=False,
                            should_reset_prefix_cache=True,
                            should_profile=False,
                        )
                    runs = [
                        engine.run(
                            requests,
                            eos_token_id=-1,
                            stop_on_eos=False,
                            should_reset_prefix_cache=True,
                            should_profile=False,
                        )
                        for _ in range(repeats)
                    ]

                revisit_seq = runs[0].sequences[3]
                if revisit_seq.initial_prefix_cache_hit_tokens != 0:
                    raise RuntimeError(
                        f"L={length} {mode}: 干扰请求未完全挤出 GPU L1 "
                        f"(hit={revisit_seq.initial_prefix_cache_hit_tokens})"
                    )
                if (
                    mode != "recompute_only"
                    and revisit_seq.initial_external_cache_hit_tokens != length
                ):
                    raise RuntimeError(
                        f"L={length} {mode}: 期望 CPU L2 命中 {length} Token，"
                        f"实际为 {revisit_seq.initial_external_cache_hit_tokens}"
                    )

                makespans = [r.schedule_metrics.makespan_ms for r in runs]
                revisit_prefills = [r.request_metrics[3].prefill_ms for r in runs]
                revisit_waits = [
                    r.request_metrics[3].initial_remote_kv_wait_ms for r in runs
                ]
                revisit_recoveries = [
                    pf + wt for pf, wt in zip(revisit_prefills, revisit_waits)
                ]
                recomputed = [r.schedule_metrics.num_recomputed_tokens for r in runs]

                if mode == "recompute_only":
                    zero_stats = DistributionStats.from_samples([0.0] * repeats)
                    store_ms = zero_stats
                    load_ms = zero_stats
                    store_sub = zero_stats
                    load_sub = zero_stats
                    wait_ms = zero_stats
                    hidden_ratio = zero_stats
                    load_gbs = zero_stats
                    overlapped_mean = 0.0
                    transfer_backend: TransferBackendKind | None = None
                else:
                    oms = []
                    for r in runs:
                        assert r.offloading_metrics is not None
                        oms.append(r.offloading_metrics)
                    store_ms = DistributionStats.from_samples(
                        [om.store_transfer_ms for om in oms]
                    )
                    load_ms = DistributionStats.from_samples(
                        [om.load_transfer_ms for om in oms]
                    )
                    store_sub = DistributionStats.from_samples(
                        [om.store_submit_ms for om in oms]
                    )
                    load_sub = DistributionStats.from_samples(
                        [om.load_submit_ms for om in oms]
                    )
                    wait_ms = DistributionStats.from_samples(
                        [om.transfer_wait_ms for om in oms]
                    )
                    hidden_ratio = DistributionStats.from_samples(
                        [om.hidden_transfer_ratio for om in oms]
                    )
                    load_gbs = DistributionStats.from_samples(
                        [om.load_gb_per_s for om in oms]
                    )
                    overlapped_mean = sum(om.num_overlapped_steps for om in oms) / len(
                        oms
                    )
                    transfer_backend = oms[0].transfer_backend

                entry = RecoveryModeEntry(
                    context_tokens=length,
                    mode=mode,
                    gpu_num_blocks=gpu_num_blocks,
                    cpu_num_blocks=None if mode == "recompute_only" else cpu_num_blocks,
                    revisit_l1_hit_tokens=revisit_seq.initial_prefix_cache_hit_tokens,
                    revisit_l2_hit_tokens=revisit_seq.initial_external_cache_hit_tokens,
                    makespan_ms=DistributionStats.from_samples(makespans),
                    revisit_prefill_ms=DistributionStats.from_samples(revisit_prefills),
                    revisit_remote_kv_wait_ms=DistributionStats.from_samples(
                        revisit_waits
                    ),
                    revisit_recovery_ms=DistributionStats.from_samples(
                        revisit_recoveries
                    ),
                    store_transfer_ms=store_ms,
                    load_transfer_ms=load_ms,
                    store_submit_ms=store_sub,
                    load_submit_ms=load_sub,
                    transfer_wait_ms=wait_ms,
                    hidden_transfer_ratio=hidden_ratio,
                    load_gb_per_s=load_gbs,
                    num_recomputed_tokens=sum(recomputed) / len(recomputed),
                    num_overlapped_steps=overlapped_mean,
                    transfer_backend=transfer_backend,
                )
                entries.append(entry)
                entry_by_key[(length, mode)] = entry
                emit_progress(
                    on_progress,
                    f"[recovery] [{case_number}/{total_cases}] "
                    f"L={length}, mode={mode} 完成: "
                    f"recov={entry.revisit_recovery_ms.median:.2f}ms, "
                    f"makespan={entry.makespan_ms.median:.2f}ms",
                )

    summaries: list[RecoveryLengthSummary] = []
    sync_crossover: int | None = None
    async_crossover: int | None = None
    for length in length_tuple:
        recomp = entry_by_key.get((length, "recompute_only"))
        if recomp is None:
            continue
        recomp_ms = recomp.revisit_recovery_ms.median
        sync_entry = entry_by_key.get((length, "l2_sync_load"))
        async_entry = entry_by_key.get((length, "l2_async_load"))
        sync_ms = (
            sync_entry.revisit_recovery_ms.median if sync_entry is not None else None
        )
        async_ms = (
            async_entry.revisit_recovery_ms.median if async_entry is not None else None
        )
        ref_l2 = sync_entry if sync_entry is not None else async_entry
        roundtrip_ms = (
            ref_l2.store_transfer_ms.median + ref_l2.load_transfer_ms.median
            if ref_l2 is not None
            else None
        )
        sync_speedup = (
            recomp_ms / sync_ms if sync_ms is not None and sync_ms > 0.0 else None
        )
        async_speedup = (
            recomp_ms / async_ms if async_ms is not None and async_ms > 0.0 else None
        )
        roundtrip_ratio = (
            recomp_ms / roundtrip_ms
            if roundtrip_ms is not None and roundtrip_ms > 0.0
            else None
        )
        if sync_crossover is None and sync_speedup is not None and sync_speedup > 1.0:
            sync_crossover = length
        if async_crossover is None and async_speedup is not None and async_speedup > 1.0:
            async_crossover = length
        summaries.append(
            RecoveryLengthSummary(
                context_tokens=length,
                recompute_recovery_ms=recomp_ms,
                sync_load_recovery_ms=sync_ms,
                async_load_recovery_ms=async_ms,
                l2_roundtrip_ms=roundtrip_ms,
                sync_load_speedup=sync_speedup,
                async_load_speedup=async_speedup,
                recompute_vs_roundtrip_ratio=roundtrip_ratio,
            )
        )

    return RecoveryBenchmarkResult(
        device=str(resolved_device),
        dtype=model_config.dtype,
        block_size=block_size,
        token_budget=effective_budget,
        attention_backend=resolved_attn,
        cudagraph_mode=resolved_cg,
        lengths=length_tuple,
        modes=mode_tuple,
        warmup=warmup,
        repeats=repeats,
        entries=tuple(entries),
        length_summaries=tuple(summaries),
        sync_crossover_tokens=sync_crossover,
        async_crossover_tokens=async_crossover,
    )


def format_recovery_table(result: RecoveryBenchmarkResult) -> str:
    """将上下文恢复曲线微基准结果格式化为终端表格。"""
    lines = [
        f"KV Offloading Recovery Microbenchmark "
        f"(device={result.device}, dtype={result.dtype}, block_size={result.block_size}, "
        f"budget={result.token_budget}, attn={result.attention_backend}, "
        f"cg={result.cudagraph_mode.value}, repeats={result.repeats})",
    ]
    headers = [
        "ctx_tok",
        "mode",
        "L2_hit",
        "recov_ms",
        "rem_wt_ms",
        "store_ms",
        "load_ms",
        "sub_ms",
        "wait_ms",
        "hidden",
        "load_GB/s",
        "makespan",
    ]
    rows = [
        [
            str(e.context_tokens),
            e.mode,
            str(e.revisit_l2_hit_tokens),
            f"{e.revisit_recovery_ms.median:.2f}",
            f"{e.revisit_remote_kv_wait_ms.median:.2f}",
            f"{e.store_transfer_ms.median:.2f}",
            f"{e.load_transfer_ms.median:.2f}",
            f"{e.store_submit_ms.median + e.load_submit_ms.median:.3f}",
            f"{e.transfer_wait_ms.median:.2f}",
            f"{e.hidden_transfer_ratio.median * 100:.1f}%",
            f"{e.load_gb_per_s.median:.2f}",
            f"{e.makespan_ms.median:.2f}",
        ]
        for e in result.entries
    ]
    lines.extend(render_table(headers, rows, left_aligned_cols=frozenset({1})))
    if result.length_summaries:
        lines.append("")
        sum_headers = [
            "ctx_tok",
            "recomp_ms",
            "sync_ms",
            "sync_x",
            "async_ms",
            "async_x",
            "rt_dma_ms",
            "recomp/rt",
        ]
        sum_rows = [
            [
                str(s.context_tokens),
                f"{s.recompute_recovery_ms:.2f}",
                f"{s.sync_load_recovery_ms:.2f}"
                if s.sync_load_recovery_ms is not None
                else "-",
                f"{s.sync_load_speedup:.2f}x" if s.sync_load_speedup is not None else "-",
                f"{s.async_load_recovery_ms:.2f}"
                if s.async_load_recovery_ms is not None
                else "-",
                f"{s.async_load_speedup:.2f}x"
                if s.async_load_speedup is not None
                else "-",
                f"{s.l2_roundtrip_ms:.2f}" if s.l2_roundtrip_ms is not None else "-",
                f"{s.recompute_vs_roundtrip_ratio:.2f}x"
                if s.recompute_vs_roundtrip_ratio is not None
                else "-",
            ]
            for s in result.length_summaries
        ]
        lines.extend(render_table(sum_headers, sum_rows))
        lines.append(
            f"  Crossover context tokens: sync_load={result.sync_crossover_tokens}, "
            f"async_load={result.async_crossover_tokens}"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KV Cache Offloading 上下文恢复曲线与交叉点微基准（L2 恢复 vs GPU 重算）"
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
        "--lengths",
        nargs="+",
        type=int,
        default=list(DEFAULT_RECOVERY_LENGTHS),
        help="扫描的上下文长度列表（须为 block-size 正整数倍，默认: 256 512 1024 2048 4096）",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(RECOVERY_MODES),
        default=list(RECOVERY_MODES),
        help="参与对比的恢复模式（默认: recompute_only l2_sync_load l2_async_load）",
    )
    parser.add_argument("--token-budget", type=int, default=256)
    parser.add_argument(
        "--attention-backend",
        choices=list(ATTENTION_BACKEND_KINDS),
        default="flash",
        help="EngineCore 使用的 Attention 后端（默认: %(default)s）",
    )
    parser.add_argument(
        "--cudagraph-mode",
        choices=[m.value for m in CudaGraphMode],
        default=CudaGraphMode.FULL_AND_PIECEWISE.value,
        help="EngineCore 使用的 CUDA Graph 模式（默认: %(default)s）",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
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

    print_progress(f"[recovery] 解析模型配置 {args.model} (dtype={args.dtype})...")
    model_config = ModelConfig.from_pretrained(
        args.model, revision=args.revision, dtype=args.dtype
    )
    attention_backend = parse_attention_backend_kind(args.attention_backend)
    cudagraph_mode = CudaGraphMode.from_str(args.cudagraph_mode)

    with open_resource_pool():
        result = run_recovery_benchmark(
            model_config,
            device,
            lengths=args.lengths,
            block_size=args.block_size,
            token_budget=args.token_budget,
            attention_backend=attention_backend,
            cudagraph_mode=cudagraph_mode,
            modes=args.modes,
            warmup=args.warmup,
            repeats=args.repeats,
            seed=args.seed,
            on_progress=print_progress,
        )
    print()
    print(format_recovery_table(result))

    payload = build_base_payload(
        device,
        benchmark="kv_offloading_recovery",
        model=args.model,
        revision=model_config.revision,
        dtype=args.dtype,
    )
    payload["result"] = result.to_dict()
    write_json_output(args.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
