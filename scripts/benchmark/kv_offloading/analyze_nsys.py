#!/usr/bin/env python3
"""Nsight Systems SQLite 与微基准 JSON 对照分析脚本（KV Cache Offloading）。

从 `nsys export --type sqlite` 产出的 SQLite 数据库与配套微基准 JSON 中提取
`load_stream` 大块 H2D、`compute_stream` 元数据 H2D 排队延迟、GPU Compute 重叠率与
发射前 GPU 空闲气泡，用于量化验证 `async_load` 是否发生 H2D Copy Engine 队头阻塞。

典型运行命令：

    python scripts/benchmark/kv_offloading/analyze_nsys.py \\
      tmp/profiles/async-load-stall/before \\
      tmp/profiles/async-load-stall/after_fix1 \\
      tmp/profiles/async-load-stall/after_fix2
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class MetaH2DSummary:
    """`load_stream` 大块 H2D 窗口内关联到的单笔 `compute_stream` 元数据 H2D 摘要。"""

    num_bytes: int
    gpu_duration_us: float
    queue_delay_ms: float | None
    rel_load_start_ms: float
    rel_load_end_ms: float


@dataclass(frozen=True, slots=True)
class LoadBatchAnalysis:
    """单笔大块 `load_stream` H2D 与 `compute_stream` 计算重叠的精确硬件时间轴统计。"""

    stream_id: int
    batch_idx: int
    load_bytes: int
    load_copy_count: int
    load_duration_ms: float
    has_concurrent_d2h: bool
    compute_overlap_ms: float
    compute_overlap_pct: float
    overlapping_cudagraphs: int
    first_compute_rel_load_start_ms: float | None
    gpu_idle_gap_around_submit_ms: float
    meta_h2d_count: int
    meta_h2d_max_bytes: int
    meta_h2d_max_queue_delay_ms: float | None
    meta_h2d_first3: tuple[MetaH2DSummary, ...]


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start_ns, end_ns in ordered[1:]:
        prev_start_ns, prev_end_ns = merged[-1]
        if start_ns <= prev_end_ns:
            if end_ns > prev_end_ns:
                merged[-1] = (prev_start_ns, end_ns)
        else:
            merged.append((start_ns, end_ns))
    return merged


def _overlap_ns(window: tuple[int, int], intervals: list[tuple[int, int]]) -> int:
    win_start_ns, win_end_ns = window
    total_ns = 0
    for start_ns, end_ns in intervals:
        if end_ns <= win_start_ns:
            continue
        if start_ns >= win_end_ns:
            break
        total_ns += min(win_end_ns, end_ns) - max(win_start_ns, start_ns)
    return total_ns


def _load_compute_intervals(
    conn: sqlite3.Connection, compute_stream: int = 7
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    kernels = conn.execute(
        "SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE streamId = ?",
        (compute_stream,),
    ).fetchall()
    graphs = conn.execute(
        "SELECT start, end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE streamId = ?",
        (compute_stream,),
    ).fetchall()
    all_compute = _merge_intervals(kernels + graphs)
    return all_compute, sorted(graphs)


def analyze_load_batches(
    sqlite_path: Path,
    *,
    min_load_bytes: int = 50_000_000,
    compute_stream: int = 7,
    keep_last_per_stream: int | None = None,
) -> list[LoadBatchAnalysis]:
    """解析 SQLite 中全部大块 H2D（`copyKind = 1`），计算重叠度与元数据排队延迟。"""
    conn = sqlite3.connect(str(sqlite_path))
    try:
        compute_intervals, graph_intervals = _load_compute_intervals(conn, compute_stream)

        # 非 compute_stream 上的大块 H2D 传输（copyKind = 1 => HtoD）
        loads = conn.execute(
            """
            SELECT streamId, start, end, bytes, copyCount, correlationId
            FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind = 1 AND streamId != ? AND bytes >= ?
            ORDER BY streamId, start
            """,
            (compute_stream, min_load_bytes),
        ).fetchall()

        by_stream: dict[int, list[tuple[int, int, int, int, int, int]]] = {}
        for row in loads:
            by_stream.setdefault(row[0], []).append(row)

        # 预加载 compute_stream 上的 H2D 拷贝及其 CPU Runtime 发射时间戳
        meta_h2ds = conn.execute(
            """
            SELECT m.start, m.end, m.bytes, m.copyCount,
                   r.start AS rt_start, r.end AS rt_end
            FROM CUPTI_ACTIVITY_KIND_MEMCPY m
            LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
              ON m.correlationId = r.correlationId
            WHERE m.streamId = ? AND m.copyKind = 1
            ORDER BY m.start
            """,
            (compute_stream,),
        ).fetchall()

        # 非 compute_stream 上的大块 D2H（用于识别 decode_stall 双流并发试次）
        d2hs = conn.execute(
            """
            SELECT streamId, start, end, bytes
            FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind = 2 AND streamId != ? AND bytes >= ?
            ORDER BY start
            """,
            (compute_stream, min_load_bytes),
        ).fetchall()
    finally:
        conn.close()

    results: list[LoadBatchAnalysis] = []
    for stream_id, rows in sorted(by_stream.items()):
        selected = (
            rows[-keep_last_per_stream:]
            if keep_last_per_stream is not None and len(rows) > keep_last_per_stream
            else rows
        )
        for batch_idx, (_, load_start, load_end, load_bytes, load_cnt, _) in enumerate(
            selected
        ):
            load_duration_ms = (load_end - load_start) / 1e6
            has_concurrent_d2h = any(
                d2h_start <= load_end and d2h_end >= load_start
                for _, d2h_start, d2h_end, _ in d2hs
            )

            matched_meta = [
                (ms, me, mbytes, mcnt, rts, rte)
                for ms, me, mbytes, mcnt, rts, rte in meta_h2ds
                if (
                    rts is not None
                    and (load_start - 2_000_000) <= rts <= (load_end + 500_000)
                )
                or (rts is None and load_start <= ms <= (load_end + 2_000_000))
            ]

            ov_ns = _overlap_ns((load_start, load_end), compute_intervals)
            ov_ms = ov_ns / 1e6
            ov_pct = (
                (ov_ns / (load_end - load_start) * 100.0)
                if load_end > load_start
                else 0.0
            )

            first_comp_start_rel_ms: float | None = None
            for comp_start, comp_end in compute_intervals:
                if comp_end > load_start:
                    first_comp_start_rel_ms = (comp_start - load_start) / 1e6
                    break

            prev_comp_end: int | None = None
            for comp_start, comp_end in compute_intervals:
                if comp_start <= load_start < comp_end:
                    prev_comp_end = load_start
                    break
                if comp_end <= load_start:
                    prev_comp_end = comp_end
                else:
                    break
            gpu_gap_ms = 0.0
            if prev_comp_end is not None and prev_comp_end < load_start:
                next_comp_start: int | None = None
                for comp_start, _ in compute_intervals:
                    if comp_start >= prev_comp_end:
                        next_comp_start = comp_start
                        break
                if next_comp_start is not None:
                    gpu_gap_ms = (next_comp_start - prev_comp_end) / 1e6

            ov_graphs = sum(
                1
                for g_start, g_end in graph_intervals
                if g_end > load_start and g_start < load_end
            )

            meta_summaries: list[MetaH2DSummary] = []
            for ms, me, mbytes, _, rts, _ in matched_meta:
                q_ms = ((ms - rts) / 1e6) if rts is not None else None
                meta_summaries.append(
                    MetaH2DSummary(
                        num_bytes=mbytes,
                        gpu_duration_us=(me - ms) / 1e3,
                        queue_delay_ms=round(q_ms, 3) if q_ms is not None else None,
                        rel_load_start_ms=round((ms - load_start) / 1e6, 3),
                        rel_load_end_ms=round((ms - load_end) / 1e6, 3),
                    )
                )

            queue_delays = [
                m.queue_delay_ms for m in meta_summaries if m.queue_delay_ms is not None
            ]
            results.append(
                LoadBatchAnalysis(
                    stream_id=stream_id,
                    batch_idx=batch_idx,
                    load_bytes=load_bytes,
                    load_copy_count=load_cnt,
                    load_duration_ms=round(load_duration_ms, 3),
                    has_concurrent_d2h=has_concurrent_d2h,
                    compute_overlap_ms=round(ov_ms, 3),
                    compute_overlap_pct=round(ov_pct, 1),
                    overlapping_cudagraphs=ov_graphs,
                    first_compute_rel_load_start_ms=(
                        round(first_comp_start_rel_ms, 3)
                        if first_comp_start_rel_ms is not None
                        else None
                    ),
                    gpu_idle_gap_around_submit_ms=round(gpu_gap_ms, 3),
                    meta_h2d_count=len(meta_summaries),
                    meta_h2d_max_bytes=max(
                        (m.num_bytes for m in meta_summaries), default=0
                    ),
                    meta_h2d_max_queue_delay_ms=(
                        max(queue_delays) if queue_delays else None
                    ),
                    meta_h2d_first3=tuple(meta_summaries[:3]),
                )
            )
    return results


def _metric_value(raw: Any) -> float:
    if isinstance(raw, dict):
        return float(raw["median"])
    return float(raw)


def _print_batch_row(row: LoadBatchAnalysis, *, prefix: str) -> None:
    print(
        f"{prefix}stream={row.stream_id} #{row.batch_idx} "
        f"| load={row.load_duration_ms:6.2f}ms "
        f"| comp_ov={row.compute_overlap_ms:6.2f}ms ({row.compute_overlap_pct:5.1f}%) "
        f"| ov_cg={row.overlapping_cudagraphs} "
        f"| first_comp_rel={row.first_compute_rel_load_start_ms}ms "
        f"| gpu_gap={row.gpu_idle_gap_around_submit_ms}ms "
        f"| meta_h2d: cnt={row.meta_h2d_count} max_B={row.meta_h2d_max_bytes} "
        f"max_q={row.meta_h2d_max_queue_delay_ms}ms"
    )
    for meta in row.meta_h2d_first3:
        print(
            f"{prefix}    meta: {meta.num_bytes:6d}B "
            f"| q_delay={meta.queue_delay_ms}ms "
            f"| rel_load_start={meta.rel_load_start_ms}ms "
            f"| rel_load_end={meta.rel_load_end_ms}ms"
        )


def summarize_dir(profile_dir: Path) -> None:
    """汇总单个 Profile 目录下全部对照实验的 JSON 指标与 SQLite 硬件时间轴证据。"""
    print(f"================ {profile_dir} ================")

    # 1. sync_vs_async_tb2048
    sva_json = profile_dir / "sync_vs_async_tb2048.json"
    sva_sql = profile_dir / "sync_vs_async_tb2048.sqlite"
    if sva_json.exists():
        data = json.loads(sva_json.read_text(encoding="utf-8"))
        print("\n[1] sync_vs_async_tb2048 (JSON metrics):")
        for case in data["cases"]:
            kvo = case["kv_offloading_config"]
            sched = case["schedule"]
            om = case["offloading_metrics"]
            sd = case["group_metrics"]["steady_decode"]
            label = (
                f"sync_load(max={kvo['sync_load_max_blocks']})"
                if kvo["sync_load_max_blocks"] > 0
                else "async_load(max=0)"
            )
            prep_pct = _metric_value(sched["cache_management_fraction"]) * 100.0
            hidden_pct = _metric_value(om["hidden_transfer_ratio"]) * 100.0
            print(
                f"  {label:24s} "
                f"| makespan={_metric_value(sched['makespan_ms']):7.2f}ms "
                f"| wall={_metric_value(case['e2e_wall_ms']):7.2f}ms "
                f"| prep={_metric_value(sched['cache_management_ms']):6.2f}ms "
                f"({prep_pct:4.1f}%) "
                f"| steady_ITL p50={_metric_value(sd['itl_ms_p50']):5.2f} "
                f"p95={_metric_value(sd['itl_ms_p95']):5.2f} "
                f"max={_metric_value(sd['itl_ms_max']):6.2f}ms "
                f"| wait={_metric_value(om['transfer_wait_ms']):6.2f}ms "
                f"| load_dma={_metric_value(om['load_transfer_ms']):6.2f}ms "
                f"| hidden={hidden_pct:5.1f}%"
            )
    if sva_sql.exists():
        rows = analyze_load_batches(
            sva_sql, min_load_bytes=100_000_000, keep_last_per_stream=4
        )
        print("[1] sync_vs_async_tb2048 (SQLite measured 4 loads per stream):")
        for row in rows:
            _print_batch_row(row, prefix="  ")

    # 2. recovery_tb2048 & recovery_tb256_control
    for stem in ("recovery_tb2048", "recovery_tb256_control"):
        rec_json = profile_dir / f"{stem}.json"
        rec_sql = profile_dir / f"{stem}.sqlite"
        if rec_json.exists():
            data = json.loads(rec_json.read_text(encoding="utf-8"))
            entry = data["result"]["entries"][0]
            print(
                f"\n[2] {stem} (JSON): "
                f"makespan={entry['makespan_ms']['median']:.2f}ms "
                f"| rem_wait={entry['revisit_remote_kv_wait_ms']['median']:.2f}ms "
                f"| prefill={entry['revisit_prefill_ms']['median']:.2f}ms "
                f"| load_dma={entry['load_transfer_ms']['median']:.2f}ms "
                f"| load_sub={entry['load_submit_ms']['median']:.2f}ms "
                f"| ov_steps={entry['num_overlapped_steps']}"
            )
        if rec_sql.exists():
            rows = analyze_load_batches(
                rec_sql, min_load_bytes=100_000_000, keep_last_per_stream=1
            )
            for row in rows:
                _print_batch_row(row, prefix="    ")

    # 3. decode_stall_512
    dec_json = profile_dir / "decode_stall_512.json"
    dec_sql = profile_dir / "decode_stall_512.sqlite"
    if dec_json.exists():
        data = json.loads(dec_json.read_text(encoding="utf-8"))
        entry = data["result"]["entries"][0]
        print(
            f"\n[3] decode_stall_512 (JSON): "
            f"ctrl={entry['control_decode_wall_ms']['median']:.2f}ms "
            f"(model={entry['control_decode_model_ms']['median']:.2f}ms) "
            f"| sync_tot={entry['sync_total_wall_ms']['median']:.2f}ms "
            f"| async_dec={entry['async_decode_wall_ms']['median']:.2f}ms "
            f"(model={entry['async_decode_model_ms']['median']:.2f}ms, "
            f"delta={entry['async_decode_slowdown_ms']:+.2f}ms) "
            f"| async_tot={entry['async_total_wall_ms']['median']:.2f}ms "
            f"| hidden={entry['async_hidden_stall_ratio'] * 100.0:.1f}%"
        )
    if dec_sql.exists():
        rows = analyze_load_batches(
            dec_sql, min_load_bytes=50_000_000, keep_last_per_stream=4
        )
        async_rows = [row for row in rows if row.has_concurrent_d2h]
        print(f"    SQLite async dual-stream trials (last {len(async_rows)}):")
        for row in async_rows[-2:]:
            _print_batch_row(row, prefix="    ")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="解析 Nsight Systems SQLite 与 KV Offloading 微基准 JSON 对照数据"
    )
    parser.add_argument(
        "profile_dirs",
        nargs="+",
        type=Path,
        help="包含 *.sqlite 与 *.json 的 Profile 目录（支持传多个目录按序对照）",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    for profile_dir in args.profile_dirs:
        summarize_dir(profile_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
