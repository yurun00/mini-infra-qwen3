#!/usr/bin/env python3
r"""Piecewise CUDA Graph Nsight Systems 采集与 CPU-GPU 时间线空泡分析脚本。

在 ragged-batch(token_budget=256) + paged-kv-cache(block_size=16) + flash 下的典型混批
稀释负载 `long_prefill_dilution`（4x256 持续 Decode + t=100ms 插入 2x2048 长 Prompt，
`max_running_requests=8`）中，使用 `--capture-range=cudaProfilerApi` 精准剥离模型加载、
`capture_model()` 与 warmup，仅采集稳态推理步的五条对比路径：
- `none_graph`: `cudagraph_mode=none`（eager 基线，graph 粒度）
- `full_decode_graph`: `cudagraph_mode=full-decode`（纯 Decode 整图，MIXED 仍 eager）
- `piecewise_graph`: `cudagraph_mode=piecewise`（Decode 与 MIXED 均走 L+1 段图）
- `full_and_piecewise_graph`: `cudagraph_mode=full-and-piecewise`
  （纯 Decode 整图 + MIXED 分段图）
- `piecewise_node`: `cudagraph_mode=piecewise`（`--cuda-graph-trace=node`，拆解段内
  Kernel 与 `workspace.*.copy_()` 占比；不用于评估空泡与端到端延迟）

默认将新产物写入 `tmp/nsys/cuda_graph_piecewise`（避免覆盖 `results/` 归档目录）；
结果分析会同时导出 `nsys stats` 报表（`*.stats.txt`）与基于 `.sqlite` 的精确 GPU 占空比 /
空泡拆解（`summary.local.json`）。

典型运行命令：

1. 预览完整命令计划（Dry Run，无需 GPU 或 nsys）：
    python scripts/profiling/nsys/cuda_graph_piecewise/capture.py --dry-run

2. 采集全部五条路径并输出统计汇总与空泡分析：
    python scripts/profiling/nsys/cuda_graph_piecewise/capture.py \
      --output-dir scripts/profiling/nsys/cuda_graph_piecewise/results

3. 仅对已有 `.nsys-rep` 重新运行 `nsys stats` 与 SQLite 空泡分析：
    python scripts/profiling/nsys/cuda_graph_piecewise/capture.py \
      --stats-only \
      --output-dir scripts/profiling/nsys/cuda_graph_piecewise/results
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CUDA_ALLOC_CONF = "expandable_segments:True"

# 对齐 benchmarks/specs/scheduler/eager-vs-cuda-graph-serving.yaml 的
# long_prefill_dilution 负载：4 条 256-token 持续 Decode + t=100ms 抵达 2 条 2048-token。
_DEFAULT_PROMPT_LENS: tuple[int, ...] = (256, 256, 256, 256, 2048, 2048)
_DEFAULT_OUTPUT_BUDGETS: tuple[int, ...] = (64, 64, 64, 64, 32, 32)
_DEFAULT_ARRIVAL_TIMES_MS: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 100.0, 100.0)
_DEFAULT_STATS_REPORTS = (
    "cuda_api_sum,cuda_gpu_kern_sum,cuda_kern_exec_sum,"
    "cuda_gpu_mem_time_sum,nvtx_gpu_proj_sum"
)


@dataclass(frozen=True)
class _CaptureTarget:
    """单条 Nsight Systems 对比采集路径。"""

    name: str
    cudagraph_mode: str
    graph_trace: str


_TARGETS: dict[str, _CaptureTarget] = {
    "none_graph": _CaptureTarget(
        name="none_graph",
        cudagraph_mode="none",
        graph_trace="graph",
    ),
    "full_decode_graph": _CaptureTarget(
        name="full_decode_graph",
        cudagraph_mode="full-decode",
        graph_trace="graph",
    ),
    "piecewise_graph": _CaptureTarget(
        name="piecewise_graph",
        cudagraph_mode="piecewise",
        graph_trace="graph",
    ),
    "full_and_piecewise_graph": _CaptureTarget(
        name="full_and_piecewise_graph",
        cudagraph_mode="full-and-piecewise",
        graph_trace="graph",
    ),
    "piecewise_node": _CaptureTarget(
        name="piecewise_node",
        cudagraph_mode="piecewise",
        graph_trace="node",
    ),
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Piecewise CUDA Graph Nsight Systems 采集与 CPU-GPU 时间线空泡分析脚本"
        )
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=tuple(_TARGETS),
        default=list(_TARGETS),
        help="要采集或汇总的目标列表（默认: 全部五条）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tmp/nsys/cuda_graph_piecewise"),
        help="采集产物输出目录（默认: %(default)s）",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="可选：模型 ID 或本地路径（默认使用 mini_infra.model.DEFAULT_MODEL_ID）",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="可选：模型版本（默认按 MODEL_REVISIONS 自动解析）",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=16,
        help="Paged KV Cache physical block 大小（默认: %(default)s）",
    )
    parser.add_argument(
        "--max-running-requests",
        type=int,
        default=8,
        help="调度器并发上限（默认: %(default)s）",
    )
    parser.add_argument(
        "--token-budget",
        type=int,
        default=256,
        help="ragged-batch 单步 Token 硬预算（默认: %(default)s）",
    )
    parser.add_argument(
        "--attention-backend",
        choices=("flash", "eager"),
        default="flash",
        help="Attention 计算后端（默认: %(default)s）",
    )
    parser.add_argument(
        "--prompt-lens",
        type=int,
        nargs="+",
        default=list(_DEFAULT_PROMPT_LENS),
        help="逐请求 Prompt 长度列表（默认: 256 256 256 256 2048 2048）",
    )
    parser.add_argument(
        "--output-budgets",
        type=int,
        nargs="+",
        default=list(_DEFAULT_OUTPUT_BUDGETS),
        help="逐请求输出 Token 预算列表（默认: 64 64 64 64 32 32）",
    )
    parser.add_argument(
        "--arrival-times-ms",
        type=float,
        nargs="+",
        default=list(_DEFAULT_ARRIVAL_TIMES_MS),
        help="逐请求到达时间列表 ms（默认: 0 0 0 0 100 100）",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="进入 cudaProfilerStart 前的预热轮次（默认: %(default)s）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="合成 Prompt 随机种子（默认: %(default)s）",
    )
    parser.add_argument(
        "--stats-reports",
        default=_DEFAULT_STATS_REPORTS,
        help="传给 nsys stats --report 的报表列表（默认: %(default)s）",
    )
    parser.add_argument(
        "--python-bin",
        default=None,
        help="可选：显式指定 Python 可执行文件路径（默认优先使用 .venv/bin/python）",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="跳过 nsys profile，仅对 --output-dir 中已有的 .nsys-rep 导出报表与空泡分析",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印将要执行的命令，不运行 nsys 或加载模型",
    )
    # 供 nsys profile 子进程调用的内部模式：在单一 EngineCore 上完成捕获、warmup 后，
    # 用 cudaProfilerStart/Stop + 步级 NVTX 精确包裹稳态 measured run。
    parser.add_argument(
        "--run-workload",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--cudagraph-mode",
        default="none",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def _resolve_python_bin(explicit: str | None) -> str:
    """解析用于运行 workload 的 Python 路径，优先使用仓库内 .venv/bin/python。"""
    if explicit is not None:
        return explicit
    venv_python = _REPO_ROOT / ".venv" / "bin" / "python"
    if venv_python.exists():
        return str(venv_python)
    return sys.executable


def _validate_workload_args(args: argparse.Namespace) -> None:
    if args.block_size < 1:
        raise ValueError("--block-size 必须大于 0")
    if args.max_running_requests < 1:
        raise ValueError("--max-running-requests 必须大于 0")
    if args.token_budget < args.max_running_requests:
        raise ValueError("--token-budget 不能小于 --max-running-requests")
    if args.warmup < 0:
        raise ValueError("--warmup 不能为负数")
    n_reqs = len(args.prompt_lens)
    if n_reqs < 1:
        raise ValueError("--prompt-lens 不能为空")
    if len(args.output_budgets) != n_reqs or len(args.arrival_times_ms) != n_reqs:
        raise ValueError(
            "--prompt-lens / --output-budgets / --arrival-times-ms 长度必须一致"
        )
    if any(length < 1 for length in args.prompt_lens):
        raise ValueError("--prompt-lens 中每个长度必须大于 0")
    if any(budget < 1 for budget in args.output_budgets):
        raise ValueError("--output-budgets 中每个预算必须大于 0")


def _run_workload(args: argparse.Namespace) -> int:
    """在 nsys profile 子进程内运行稳态 workload（仅 measured 轮次处于 Profiler
    窗口内）。"""
    import torch

    from mini_infra.config import (
        BatchingMethod,
        CudaGraphMode,
        EngineConfig,
        PagedCacheConfig,
        RaggedBatchConfig,
        SchedulerConfig,
        parse_attention_backend_kind,
    )
    from mini_infra.core import (
        Request,
        infer_num_blocks_in_pool,
        num_blocks_for_tokens,
    )
    from mini_infra.device import synchronize
    from mini_infra.engine import EngineCore, EngineLayout
    from mini_infra.model import (
        DEFAULT_MODEL_ID,
        ModelConfig,
    )
    from mini_infra.profiling import ProfilerConfig

    if not torch.cuda.is_available():
        raise RuntimeError("Nsight Systems 采集需要可用的 NVIDIA CUDA GPU")

    device = torch.device("cuda")
    model_id = args.model or DEFAULT_MODEL_ID
    model_config = ModelConfig.from_pretrained(
        model_id, revision=args.revision, dtype="bfloat16"
    )

    generator = torch.Generator().manual_seed(args.seed)
    vocab_size = model_config.vocab_size
    requests = [
        Request(
            request_idx=idx,
            token_ids=tuple(
                torch.randint(1, vocab_size, (prompt_len,), generator=generator).tolist()
            ),
            max_new_tokens=output_budget,
            arrival_ms=arrival_ms,
        )
        for idx, (prompt_len, output_budget, arrival_ms) in enumerate(
            zip(args.prompt_lens, args.output_budgets, args.arrival_times_ms)
        )
    ]

    block_size = args.block_size
    max_running_requests = args.max_running_requests
    num_blocks = infer_num_blocks_in_pool(requests, max_running_requests, block_size)
    max_blocks_per_req = max(
        num_blocks_for_tokens(req.prompt_len + req.max_new_tokens - 1, block_size)
        for req in requests
    )
    paged_cache_config = PagedCacheConfig(block_size=block_size, num_blocks=num_blocks)
    scheduler_config = SchedulerConfig(
        max_running_requests=max_running_requests,
        batching_policy=RaggedBatchConfig(token_budget=args.token_budget),
    )
    cudagraph_mode = CudaGraphMode.from_str(args.cudagraph_mode)
    attention_backend = parse_attention_backend_kind(args.attention_backend)
    engine_config = EngineConfig(
        kv_cache_config=paged_cache_config,
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=scheduler_config,
        attention_backend=attention_backend,
        cudagraph_mode=cudagraph_mode,
    )
    layout = EngineLayout(
        num_blocks=num_blocks,
        max_blocks_per_req=max_blocks_per_req,
        max_running_requests=max_running_requests,
    )

    with EngineCore(
        engine_config=engine_config,
        model_config=model_config,
        device=device,
        layout=layout,
        profiler_config=ProfilerConfig.for_cuda(),
    ) as engine:
        # 1. Warmup（在 cudaProfilerStart 之外，吸收 Triton JIT 与 Allocator 冷启动）
        for _ in range(args.warmup):
            engine.run(requests, stop_on_eos=False, should_profile=False)
        synchronize(device)

        # 2. Measured Run（使用生产 CudaProfiler 自动管理 cudaProfilerStart/Stop 与步级
        #    phase:* NVTX range）
        result = engine.run(requests, stop_on_eos=False, should_profile=True)

    sm = result.schedule_metrics
    payload: dict[str, Any] = {
        "cudagraph_mode": cudagraph_mode.value,
        "attention_backend": attention_backend,
        "token_budget": args.token_budget,
        "max_running_requests": max_running_requests,
        "block_size": block_size,
        "e2e_wall_ms": result.metrics.e2e_wall_ms,
        "e2e_model_ms": result.metrics.e2e_model_ms,
        "throughput_tok_s": result.metrics.throughput_tok_s,
        "peak_allocated_mb": result.memory.peak_allocated_mb,
        "peak_reserved_mb": result.memory.peak_reserved_mb,
        "schedule_metrics": {
            "makespan_ms": sm.makespan_ms,
            "num_prefill_steps": sm.num_prefill_steps,
            "num_decode_steps": sm.num_decode_steps,
            "num_mixed_steps": sm.num_mixed_steps,
            "mean_decode_step_ms": sm.mean_decode_step_ms,
            "mean_decode_host_submit_ms": sm.mean_decode_host_submit_ms,
            "mean_mixed_step_ms": sm.mean_mixed_step_ms,
            "mean_mixed_host_submit_ms": sm.mean_mixed_host_submit_ms,
            "itl_ms_p50": sm.itl_ms_p50,
            "itl_ms_p95": sm.itl_ms_p95,
            "cache_management_fraction": sm.cache_management_fraction,
        },
        "capture_profile": (
            result.cudagraph_capture_profile.to_dict()
            if result.cudagraph_capture_profile is not None
            else None
        ),
    }

    if args.metrics_output is not None:
        args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_output.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(
        "[workload:%s] wall=%.2fms makespan=%.2fms tok/s=%.1f "
        "decode=%.2fms(host=%.2fms,n=%d) mixed=%.2fms(host=%.2fms,n=%d) "
        "ITL p50/p95=%.2f/%.2fms peak=%.1fMiB"
        % (
            cudagraph_mode.value,
            result.metrics.e2e_wall_ms,
            sm.makespan_ms,
            result.metrics.throughput_tok_s,
            sm.mean_decode_step_ms,
            sm.mean_decode_host_submit_ms,
            sm.num_decode_steps,
            sm.mean_mixed_step_ms,
            sm.mean_mixed_host_submit_ms,
            sm.num_mixed_steps,
            sm.itl_ms_p50,
            sm.itl_ms_p95,
            result.memory.peak_allocated_mb,
        ),
        flush=True,
    )
    return 0


def _build_profile_cmd(
    target: _CaptureTarget,
    args: argparse.Namespace,
    *,
    python_bin: str,
) -> list[str]:
    """构造单条路径的 `nsys profile` 完整命令。"""
    report_prefix = args.output_dir / target.name
    metrics_output = args.output_dir / f"{target.name}.metrics.local.json"
    cmd = [
        "nsys",
        "profile",
        "-o",
        str(report_prefix),
        "--force-overwrite=true",
        "--trace=cuda,nvtx,osrt",
        "--cuda-event-trace=false",
        f"--cuda-graph-trace={target.graph_trace}",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--sample=none",
        "--cpuctxsw=none",
        "--cuda-memory-usage=true",
        python_bin,
        str(Path(__file__).resolve()),
        "--run-workload",
        "--cudagraph-mode",
        target.cudagraph_mode,
        "--block-size",
        str(args.block_size),
        "--max-running-requests",
        str(args.max_running_requests),
        "--token-budget",
        str(args.token_budget),
        "--attention-backend",
        args.attention_backend,
        "--prompt-lens",
        *(str(x) for x in args.prompt_lens),
        "--output-budgets",
        *(str(x) for x in args.output_budgets),
        "--arrival-times-ms",
        *(str(x) for x in args.arrival_times_ms),
        "--warmup",
        str(args.warmup),
        "--seed",
        str(args.seed),
        "--metrics-output",
        str(metrics_output),
    ]
    if args.model is not None:
        cmd.extend(["--model", args.model])
    if args.revision is not None:
        cmd.extend(["--revision", args.revision])
    return cmd


def _build_stats_cmd(target_name: str, args: argparse.Namespace) -> list[str]:
    """构造单条路径的 `nsys stats` 汇总命令（并自动导出 .sqlite）。"""
    rep_path = args.output_dir / f"{target_name}.nsys-rep"
    return [
        "nsys",
        "stats",
        "--force-export=true",
        "--report",
        args.stats_reports,
        str(rep_path),
    ]


def _strip_nsys_notices(raw_output: str) -> str:
    """剔除 nsys stats 头部提示行，保留纯净报表正文。"""
    lines = [
        line
        for line in raw_output.splitlines()
        if not line.startswith("NOTICE:")
        and not line.startswith("        It is assumed")
        and not line.startswith("        Consider using")
        and not line.startswith("Processing [")
        and not line.startswith("Generating SQLite file")
        and not line.startswith("Exporting ")
    ]
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines) + "\n"


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> int:
    """对 [start, end) 纳秒区间求并集总时长，避免并行/重叠 GPU 事件重复计费。"""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return 0
    total = 0
    cur_s, cur_e = valid[0]
    for s, e in valid[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def _analyze_sqlite_timeline(sqlite_path: Path) -> dict[str, Any]:
    """从 nsys 导出的 SQLite 精确计算 GPU Active/Bubble 占比、Launch 次数与按阶段拆解。"""
    conn = sqlite3.connect(str(sqlite_path))
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        def _query_intervals(table: str) -> list[tuple[int, int]]:
            if table not in tables:
                return []
            return [
                (int(s), int(e))
                for s, e in conn.execute(f"SELECT start, end FROM {table}").fetchall()
                if s is not None and e is not None and e > s
            ]

        def _query_intervals_with_corr(table: str) -> list[tuple[int, int, int]]:
            if table not in tables:
                return []
            cols = {
                row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            if "correlationId" not in cols:
                return []
            return [
                (int(s), int(e), int(c))
                for s, e, c in conn.execute(
                    f"SELECT start, end, correlationId FROM {table}"
                ).fetchall()
                if s is not None and e is not None and e > s
            ]

        kernel_intervals = _query_intervals("CUPTI_ACTIVITY_KIND_KERNEL")
        graph_intervals = _query_intervals("CUPTI_ACTIVITY_KIND_CUDA_GRAPH_TRACE")
        if not graph_intervals:
            graph_intervals = _query_intervals("CUPTI_ACTIVITY_KIND_GRAPH_TRACE")
        memcpy_intervals = _query_intervals("CUPTI_ACTIVITY_KIND_MEMCPY")
        memset_intervals = _query_intervals("CUPTI_ACTIVITY_KIND_MEMSET")

        gpu_intervals = (
            kernel_intervals + graph_intervals + memcpy_intervals + memset_intervals
        )
        if not gpu_intervals:
            return {"tables": sorted(tables), "gpu_ops_count": 0}

        first_gpu_start = min(s for s, _ in gpu_intervals)
        last_gpu_end = max(e for _, e in gpu_intervals)
        gpu_span_ns = last_gpu_end - first_gpu_start
        gpu_active_ns = _merge_intervals(gpu_intervals)
        gpu_bubble_ns = max(0, gpu_span_ns - gpu_active_ns)

        # 按 correlationId 将每个 GPU 操作映射到其所属 NVTX phase 区间（区分步内与步间）
        runtime_by_corr: dict[int, tuple[int, int, str]] = {}
        api_counts: dict[str, int] = {}
        api_time_ns: dict[str, int] = {}
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables and "StringIds" in tables:
            for start, end, corr_id, raw_name in conn.execute(
                """
                SELECT r.start, r.end, r.correlationId, s.value
                FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                JOIN StringIds s ON r.nameId = s.id
                """
            ):
                base_name = str(raw_name).split("_v", 1)[0]
                runtime_by_corr[int(corr_id)] = (int(start), int(end), base_name)
                api_counts[base_name] = api_counts.get(base_name, 0) + 1
                api_time_ns[base_name] = api_time_ns.get(base_name, 0) + (
                    int(end) - int(start)
                )

        # 收集每个 NVTX phase 步区间
        phase_ranges: list[tuple[int, int, str]] = []
        if "NVTX_EVENTS" in tables:
            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(NVTX_EVENTS)").fetchall()
            }
            if "text" in cols:
                for start, end, text in conn.execute(
                    """
                    SELECT start, end, text
                    FROM NVTX_EVENTS
                    WHERE text LIKE 'phase:%' AND end IS NOT NULL AND end > start
                    ORDER BY start
                    """
                ):
                    phase_ranges.append((int(start), int(end), str(text)))

        gpu_ops_corr = (
            _query_intervals_with_corr("CUPTI_ACTIVITY_KIND_KERNEL")
            + _query_intervals_with_corr("CUPTI_ACTIVITY_KIND_CUDA_GRAPH_TRACE")
            + _query_intervals_with_corr("CUPTI_ACTIVITY_KIND_GRAPH_TRACE")
            + _query_intervals_with_corr("CUPTI_ACTIVITY_KIND_MEMCPY")
            + _query_intervals_with_corr("CUPTI_ACTIVITY_KIND_MEMSET")
        )

        # 计算各 phase 的单步 CPU 跨度、GPU 投影跨度、步内 GPU 净时长与步内空泡率
        per_phase_stats: dict[str, dict[str, Any]] = {}
        if phase_ranges:
            ops_by_step: list[list[tuple[int, int]]] = [[] for _ in phase_ranges]
            # 对每个 GPU op 按发起它的 runtime API 时间戳归属到对应的 NVTX 步
            range_starts = [s for s, _, _ in phase_ranges]
            import bisect

            for g_start, g_end, corr_id in gpu_ops_corr:
                rt = runtime_by_corr.get(corr_id)
                if rt is None:
                    continue
                api_start = rt[0]
                idx = bisect.bisect_right(range_starts, api_start) - 1
                if 0 <= idx < len(phase_ranges):
                    p_start, p_end, _ = phase_ranges[idx]
                    if p_start <= api_start <= p_end:
                        ops_by_step[idx].append((g_start, g_end))

            grouped: dict[str, list[dict[str, float]]] = {}
            inter_step_gaps_ns: list[int] = []
            prev_step_gpu_end: int | None = None
            for (p_start, p_end, p_name), step_ops in zip(phase_ranges, ops_by_step):
                if not step_ops:
                    continue
                s_gpu_start = min(s for s, _ in step_ops)
                s_gpu_end = max(e for _, e in step_ops)
                s_gpu_span = s_gpu_end - s_gpu_start
                s_gpu_active = _merge_intervals(step_ops)
                s_gpu_bubble = max(0, s_gpu_span - s_gpu_active)
                if prev_step_gpu_end is not None and s_gpu_start > prev_step_gpu_end:
                    inter_step_gaps_ns.append(s_gpu_start - prev_step_gpu_end)
                prev_step_gpu_end = s_gpu_end
                grouped.setdefault(p_name, []).append(
                    {
                        "cpu_range_ms": (p_end - p_start) / 1e6,
                        "gpu_span_ms": s_gpu_span / 1e6,
                        "gpu_active_ms": s_gpu_active / 1e6,
                        "intra_step_bubble_ms": s_gpu_bubble / 1e6,
                        "intra_step_active_ratio": (
                            s_gpu_active / s_gpu_span if s_gpu_span > 0 else 0.0
                        ),
                        "gpu_ops": float(len(step_ops)),
                    }
                )

            for p_name, entries in grouped.items():
                n = len(entries)
                mean_span = sum(e["gpu_span_ms"] for e in entries) / n
                mean_active = sum(e["gpu_active_ms"] for e in entries) / n
                mean_bubble = sum(e["intra_step_bubble_ms"] for e in entries) / n
                per_phase_stats[p_name] = {
                    "steps": n,
                    "mean_cpu_range_ms": sum(e["cpu_range_ms"] for e in entries) / n,
                    "mean_gpu_span_ms": mean_span,
                    "mean_gpu_active_ms": mean_active,
                    "mean_intra_step_bubble_ms": mean_bubble,
                    "intra_step_active_ratio": (
                        mean_active / mean_span if mean_span > 0 else 0.0
                    ),
                    "mean_gpu_ops": sum(e["gpu_ops"] for e in entries) / n,
                }
        else:
            inter_step_gaps_ns = []

        # 统计 D2D memcpy（在 node 模式下精确量化 workspace.*.copy_() 的 GPU 耗时）
        d2d_memcpy_count = 0
        d2d_memcpy_ns = 0
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            if "ENUM_CUDA_MEMCPY_OPER" in tables:
                d2d_rows = conn.execute(
                    """
                    SELECT COUNT(*), COALESCE(SUM(m.end - m.start), 0)
                    FROM CUPTI_ACTIVITY_KIND_MEMCPY m
                    JOIN ENUM_CUDA_MEMCPY_OPER e ON m.copyKind = e.id
                    WHERE e.label LIKE '%Device-to-Device%'
                    """
                ).fetchone()
            else:
                d2d_rows = conn.execute(
                    """
                    SELECT COUNT(*), COALESCE(SUM(end - start), 0)
                    FROM CUPTI_ACTIVITY_KIND_MEMCPY
                    WHERE copyKind = 8
                    """
                ).fetchone()
            if d2d_rows is not None:
                d2d_memcpy_count = int(d2d_rows[0] or 0)
                d2d_memcpy_ns = int(d2d_rows[1] or 0)

        # 统计 kernel 侧 copy 分类：须联 demangledName（shortName 会剥离模板参数，漏掉
        # index_copy_kernel_impl / direct_copy_kernel_cuda / bfloat16_copy_kernel_cuda）。
        copy_kern_ns = 0
        copy_kern_breakdown_ns: dict[str, int] = {}
        total_kern_ns = 0
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables and "StringIds" in tables:
            kern_cols = {
                row[1]
                for row in conn.execute(
                    "PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)"
                ).fetchall()
            }
            name_expr = (
                "COALESCE(k.demangledName, k.shortName)"
                if "demangledName" in kern_cols
                else "k.shortName"
            )
            for start, end, name in conn.execute(
                f"""
                SELECT k.start, k.end, s.value
                FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON {name_expr} = s.id
                """
            ):
                dur = int(end) - int(start)
                if dur <= 0:
                    continue
                total_kern_ns += dur
                lowered = str(name).lower()
                if "copy" in lowered:
                    copy_kern_ns += dur
                    if "index_copy" in lowered:
                        bucket = "index_copy"
                    elif "catarraybatchedcopy" in lowered:
                        bucket = "cat_copy"
                    elif "direct_copy" in lowered or "bfloat16_copy" in lowered:
                        bucket = "dtype_copy"
                    else:
                        bucket = "other_copy"
                    copy_kern_breakdown_ns[bucket] = (
                        copy_kern_breakdown_ns.get(bucket, 0) + dur
                    )

        return {
            "gpu_span_ms": gpu_span_ns / 1e6,
            "gpu_active_ms": gpu_active_ns / 1e6,
            "gpu_bubble_ms": gpu_bubble_ns / 1e6,
            "gpu_active_ratio": (gpu_active_ns / gpu_span_ns if gpu_span_ns > 0 else 0.0),
            "gpu_bubble_ratio": (gpu_bubble_ns / gpu_span_ns if gpu_span_ns > 0 else 0.0),
            "kernel_instances": len(kernel_intervals),
            "graph_trace_instances": len(graph_intervals),
            "memcpy_instances": len(memcpy_intervals),
            "d2d_memcpy_count": d2d_memcpy_count,
            "d2d_memcpy_total_ms": d2d_memcpy_ns / 1e6,
            "d2d_memcpy_active_share": (
                d2d_memcpy_ns / gpu_active_ns if gpu_active_ns > 0 else 0.0
            ),
            "inter_step_gap_count": len(inter_step_gaps_ns),
            "inter_step_gap_total_ms": sum(inter_step_gaps_ns) / 1e6,
            "mean_inter_step_gap_ms": (
                (sum(inter_step_gaps_ns) / len(inter_step_gaps_ns)) / 1e6
                if inter_step_gaps_ns
                else 0.0
            ),
            "key_cuda_api_calls": {
                k: api_counts.get(k, 0)
                for k in (
                    "cudaGraphLaunch",
                    "cudaLaunchKernel",
                    "cuLaunchKernel",
                    "cuLaunchKernelEx",
                    "cudaMemcpyAsync",
                    "cudaDeviceSynchronize",
                    "cudaStreamSynchronize",
                    "cudaMalloc",
                )
                if api_counts.get(k, 0) > 0
            },
            "key_cuda_api_time_ms": {
                k: round(api_time_ns.get(k, 0) / 1e6, 3)
                for k in (
                    "cudaGraphLaunch",
                    "cudaLaunchKernel",
                    "cuLaunchKernel",
                    "cuLaunchKernelEx",
                    "cudaMemcpyAsync",
                    "cudaDeviceSynchronize",
                    "cudaStreamSynchronize",
                    "cudaMalloc",
                )
                if api_counts.get(k, 0) > 0
            },
            "copy_kernel_total_ms": copy_kern_ns / 1e6,
            "copy_kernel_breakdown_ms": {
                k: round(v / 1e6, 3)
                for k, v in sorted(
                    copy_kern_breakdown_ns.items(), key=lambda kv: (-kv[1], kv[0])
                )
            },
            "all_kernel_total_ms": total_kern_ns / 1e6,
            "copy_kernel_share": (
                copy_kern_ns / total_kern_ns if total_kern_ns > 0 else 0.0
            ),
            "per_phase": per_phase_stats,
        }
    finally:
        conn.close()


def _format_cmd(cmd: Sequence[str], *, cuda_alloc_conf: str | None = None) -> str:
    prefix = (
        f"PYTORCH_CUDA_ALLOC_CONF={shlex.quote(cuda_alloc_conf)} "
        if cuda_alloc_conf is not None
        else ""
    )
    return prefix + shlex.join(cmd)


def _format_timeline_summary(target_name: str, timeline: dict[str, Any]) -> str:
    lines = [
        f" ** SQLite Timeline Bubble Breakdown ({target_name}):",
        "",
        f"  Overall GPU Span:    {timeline.get('gpu_span_ms', 0.0):.2f} ms",
        f"  Overall GPU Active:  {timeline.get('gpu_active_ms', 0.0):.2f} ms "
        f"({timeline.get('gpu_active_ratio', 0.0) * 100:.1f}%)",
        f"  Overall GPU Bubble:  {timeline.get('gpu_bubble_ms', 0.0):.2f} ms "
        f"({timeline.get('gpu_bubble_ratio', 0.0) * 100:.1f}%)",
        f"  Inter-step GPU Gaps: count={timeline.get('inter_step_gap_count', 0)}, "
        f"total={timeline.get('inter_step_gap_total_ms', 0.0):.2f} ms, "
        f"mean={timeline.get('mean_inter_step_gap_ms', 0.0):.3f} ms",
        f"  GPU Op Counts:       kernels={timeline.get('kernel_instances', 0)}, "
        f"graphs={timeline.get('graph_trace_instances', 0)}, "
        f"memcpy={timeline.get('memcpy_instances', 0)}",
        f"  Key CUDA API Calls:  {timeline.get('key_cuda_api_calls', {})}",
        f"  Key CUDA API (ms):   {timeline.get('key_cuda_api_time_ms', {})}",
    ]
    if timeline.get("d2d_memcpy_count", 0) > 0:
        lines.append(
            f"  D2D Memcpy (copy_):  count={timeline['d2d_memcpy_count']}, "
            f"total={timeline['d2d_memcpy_total_ms']:.2f} ms "
            f"({timeline['d2d_memcpy_active_share'] * 100:.2f}% of GPU active)"
        )
    if timeline.get("all_kernel_total_ms", 0.0) > 0:
        breakdown = timeline.get("copy_kernel_breakdown_ms")
        breakdown_suffix = f" {breakdown}" if breakdown else ""
        lines.append(
            f"  Copy Kernels Share:  {timeline['copy_kernel_total_ms']:.2f} ms / "
            f"{timeline['all_kernel_total_ms']:.2f} ms "
            f"({timeline['copy_kernel_share'] * 100:.1f}%){breakdown_suffix}"
        )
    per_phase = timeline.get("per_phase", {})
    if per_phase:
        lines.append("")
        lines.append(
            "  Phase         Steps  CPU(ms)  GPU_Span(ms)  GPU_Active(ms)  "
            "IntraBubble(ms)  Active(%)  Ops/step"
        )
        lines.append(
            "  ------------  -----  -------  ------------  --------------  "
            "---------------  ---------  --------"
        )
        for p_name in ("phase:prefill", "phase:mixed", "phase:decode"):
            if p_name not in per_phase:
                continue
            p = per_phase[p_name]
            lines.append(
                f"  {p_name:<12}  {p['steps']:>5d}  {p['mean_cpu_range_ms']:>7.2f}  "
                f"{p['mean_gpu_span_ms']:>12.2f}  {p['mean_gpu_active_ms']:>14.2f}  "
                f"{p['mean_intra_step_bubble_ms']:>15.2f}  "
                f"{p['intra_step_active_ratio'] * 100:>8.1f}%  "
                f"{p['mean_gpu_ops']:>8.1f}"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_workload_args(args)

    if args.run_workload:
        return _run_workload(args)

    python_bin = _resolve_python_bin(args.python_bin)
    selected_targets = [_TARGETS[name] for name in args.targets]

    if args.dry_run:
        if not args.stats_only:
            print("# --- Capture (nsys profile) ---")
            for target in selected_targets:
                cmd = _build_profile_cmd(target, args, python_bin=python_bin)
                print(_format_cmd(cmd, cuda_alloc_conf=_CUDA_ALLOC_CONF))
        print("# --- Summary (nsys stats) ---")
        for target in selected_targets:
            cmd = _build_stats_cmd(target.name, args)
            stats_path = args.output_dir / f"{target.name}.stats.txt"
            print(f"{_format_cmd(cmd)} > {shlex.quote(str(stats_path))}")
        return 0

    if shutil.which("nsys") is None:
        raise RuntimeError("未找到 nsys 可执行文件，请先安装 NVIDIA Nsight Systems")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    capture_env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": _CUDA_ALLOC_CONF}

    if not args.stats_only:
        for target in selected_targets:
            cmd = _build_profile_cmd(target, args, python_bin=python_bin)
            print(f"=== Capturing {target.name} ===", flush=True)
            print(_format_cmd(cmd, cuda_alloc_conf=_CUDA_ALLOC_CONF), flush=True)
            subprocess.run(cmd, env=capture_env, check=True)

    summary_payload: dict[str, Any] = {}
    for target in selected_targets:
        rep_path = args.output_dir / f"{target.name}.nsys-rep"
        if not rep_path.exists():
            raise FileNotFoundError(f"缺少 nsys 采集文件: {rep_path}")
        cmd = _build_stats_cmd(target.name, args)
        print(f"=== Summarizing {target.name} ===", flush=True)
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
        )
        cleaned = _strip_nsys_notices(completed.stdout)

        sqlite_path = args.output_dir / f"{target.name}.sqlite"
        timeline = _analyze_sqlite_timeline(sqlite_path) if sqlite_path.exists() else {}
        timeline_block = (
            _format_timeline_summary(target.name, timeline) if timeline else ""
        )

        metrics_path = args.output_dir / f"{target.name}.metrics.local.json"
        metrics = (
            json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics_path.exists()
            else None
        )
        summary_payload[target.name] = {
            "cudagraph_mode": target.cudagraph_mode,
            "graph_trace": target.graph_trace,
            "metrics": metrics,
            "timeline": timeline,
        }

        stats_text = cleaned + ("\n" + timeline_block if timeline_block else "")
        stats_path = args.output_dir / f"{target.name}.stats.txt"
        stats_path.write_text(stats_text, encoding="utf-8")
        print(timeline_block, flush=True)
        print(f"汇总已写入 {stats_path}", flush=True)

    summary_path = args.output_dir / "summary.local.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"综合结构化汇总已写入 {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
