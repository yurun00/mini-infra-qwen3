"""Serving 性能可视化共享数据结构、KPI 提炼、低层绘图表元与报告渲染原语。"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from mini_infra.bench.plotting._style import import_pyplot, style_axis
from mini_infra.bench.plotting.report import format_environment_header
from mini_infra.bench.plotting.tidy import (
    RecordInput,
    extract_primary_case,
    resolve_record_label,
)
from mini_infra.bench.result import (
    SchedulerBenchmarkRecord,
    SchedulerCaseRecord,
    SloTargetRecord,
    validate_benchmark_record,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

PercentileChoice = Literal["p50", "p95", "p99"]
ServingSweepKind = Literal["concurrency", "qps"]


@dataclass(frozen=True)
class ServingSuiteDisplay:
    """Serving 评测场景在报告与图表展示层的名称与负载模型元数据。"""

    table_label: str
    section_heading: str
    load_model_label: str


_STANDARD_SERVING_SUITE_DISPLAYS: dict[str, ServingSuiteDisplay] = {
    "concurrency-pareto-serving": ServingSuiteDisplay(
        table_label="并发扩展与 Pareto 前沿",
        section_heading=(
            "并发扩展与 Pareto 前沿 (Concurrency Scaling & Pareto Frontier)"
        ),
        load_model_label="Closed-Loop (mrr)",
    ),
    "arrival-rate-slo-sweep": ServingSuiteDisplay(
        table_label="在线到达率压测与 SLO",
        section_heading="在线到达率压测与 SLO (Online Serving Load Sweep & SLO)",
        load_model_label="Open-Loop (Poisson QPS)",
    ),
}

_MRR_TOKEN_RE = re.compile(r"\+mrr=\d+")
SERIES_PALETTE: tuple[str, ...] = (
    "#2980b9",
    "#e67e22",
    "#27ae60",
    "#8e44ad",
    "#e74c3c",
    "#16a085",
)
SERIES_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P")
PCT_STYLES: dict[PercentileChoice, tuple[str, str, str, str]] = {
    "p50": ("-", "o", "P50", "#2980b9"),
    "p95": ("--", "s", "P95", "#f39c12"),
    "p99": (":", "^", "P99", "#e74c3c"),
}


@dataclass(frozen=True)
class ServingPoint:
    """Serving 扫描曲线上的单个测量工作点。"""

    load_value: float
    load_label: str
    max_running_requests: int
    offered_qps: float | None
    workload_id: str
    engine_config: str
    output_tok_s: float
    output_tok_s_std: float
    total_tok_s: float | None
    req_s: float
    ttft_p50: float
    ttft_p95: float
    ttft_p99: float | None
    queue_p95: float
    tpot_p50: float | None
    tpot_p95: float | None
    tpot_p99: float | None
    itl_p50: float
    itl_p95: float
    itl_p99: float | None
    itl_max: float
    e2e_p50: float
    e2e_p95: float
    e2e_p99: float | None
    interactivity_p50: float | None
    interactivity_p95: float | None
    interactivity_p99: float | None
    slo_attainment_pct: float | None
    goodput_req_s: float | None
    goodput_tok_s: float | None
    decode_mbu_pct: float | None
    prefill_mfu_pct: float | None
    gpu_busy_pct: float | None
    kv_pool_peak_pct: float | None
    block_fill_pct: float | None
    peak_allocated_gib: float
    peak_reserved_gib: float


@dataclass(frozen=True)
class ServingSeries:
    """按扫描自变量升序排列的一条 Serving 曲线系列。"""

    label: str
    points: tuple[ServingPoint, ...]
    slo_target: SloTargetRecord | None = None


@dataclass(frozen=True)
class ServingHeadlineKpis:
    """对齐 MLPerf / InferenceMAX / vLLM 的单系列核心 Serving 结论指标。"""

    series_label: str
    peak_output_tok_s: float
    peak_output_load_label: str
    peak_total_tok_s: float | None
    best_interactivity_p50: float | None
    best_interactivity_load_label: str | None
    peak_goodput_tok_s: float | None
    peak_goodput_req_s: float | None
    peak_goodput_load_label: str | None
    interactivity_at_peak_goodput: float | None
    max_load_at_90_slo: str | None
    max_tok_s_at_90_slo: float | None
    max_load_at_99_slo: str | None
    max_tok_s_at_99_slo: float | None
    peak_decode_mbu_pct: float | None
    peak_prefill_mfu_pct: float | None
    peak_vram_gib: float
    peak_vram_pct: float | None


# ============================================================================
# 1. 校验、点构建与分组提取
# ============================================================================


def validate_scheduler_record(record: RecordInput) -> SchedulerBenchmarkRecord:
    """校验单份记录为非空 SchedulerBenchmarkRecord。"""
    parsed = validate_benchmark_record(record)
    if not isinstance(parsed, SchedulerBenchmarkRecord):
        raise ValueError(
            f"bench plot serving 仅支持 scheduler 评测记录，实际为 engine={parsed.engine!r}"
        )
    if not parsed.cases:
        raise ValueError("scheduler 评测记录不包含任何 case")
    return parsed


def validate_scheduler_records(
    records: Sequence[RecordInput],
) -> list[SchedulerBenchmarkRecord]:
    """批量校验多份 SchedulerBenchmarkRecord。"""
    if not records:
        raise ValueError("records 不能为空")
    return [validate_scheduler_record(rec) for rec in records]


def extract_suite_spec_sections(
    record: SchedulerBenchmarkRecord,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """提取并校验 suite.spec 中的 sweep 与 workload 声明（拒绝非 Suite JSON）。"""
    suite = record.suite
    if not isinstance(suite, dict) or not isinstance(suite.get("spec"), dict):
        raise ValueError(
            "bench plot serving 仅支持 mini-infra bench sweep 产出的 Suite JSON"
            "（缺少 suite.spec 声明）；非套件记录（如 release / history / 单点 case）"
            "无法校验扫描维度"
        )
    spec: dict[str, Any] = suite["spec"]
    sweep = spec.get("sweep")
    if not isinstance(sweep, dict):
        raise ValueError("suite.spec 缺少 sweep 声明，无法确认 Serving 扫描维度")
    workload = spec.get("workload")
    if not isinstance(workload, dict):
        raise ValueError("suite.spec 缺少 workload 声明，无法确认扫描负载口径")
    return spec, sweep, workload


def _case_workload_signature(
    case_obj: SchedulerCaseRecord,
) -> tuple[int, int | tuple[int, ...], int | tuple[int, ...]]:
    prompt_sig: int | tuple[int, ...] = (
        tuple(case_obj.prompt_len)
        if isinstance(case_obj.prompt_len, list)
        else case_obj.prompt_len
    )
    out_sig: int | tuple[int, ...] = (
        tuple(case_obj.max_new_tokens)
        if isinstance(case_obj.max_new_tokens, list)
        else case_obj.max_new_tokens
    )
    return (case_obj.num_total_requests, prompt_sig, out_sig)


def _format_workload_sig_brief(
    sig: tuple[int, int | tuple[int, ...], int | tuple[int, ...]],
) -> str:
    n_req, p_len, o_len = sig
    p_desc = f"list[{len(p_len)}]" if isinstance(p_len, tuple) else str(p_len)
    o_desc = f"list[{len(o_len)}]" if isinstance(o_len, tuple) else str(o_len)
    return f"(requests={n_req}, prompt_len={p_desc}, max_new_tokens={o_desc})"


def validate_compare_records_compatibility(
    records: Sequence[SchedulerBenchmarkRecord],
    series_list: Sequence[ServingSeries],
) -> None:
    """校验 compare-* 多文件/多系列间的实验口径一致性（允许跨 GPU 对比）。"""
    models = list(dict.fromkeys(r.model.model for r in records))
    if len(models) > 1:
        raise ValueError(
            f"compare-* 要求输入记录使用相同模型，当前检测到多个模型: {models}"
        )
    dtypes = list(dict.fromkeys(r.model.dtype for r in records))
    if len(dtypes) > 1:
        raise ValueError(
            f"compare-* 要求输入记录使用相同 dtype，当前检测到多个 dtype: {dtypes}"
        )

    wl_sigs = list(
        dict.fromkeys(_case_workload_signature(c) for r in records for c in r.cases)
    )
    if len(wl_sigs) > 1:
        briefs = [_format_workload_sig_brief(sig) for sig in wl_sigs]
        raise ValueError(
            "compare-* 要求输入记录使用一致的静态负载规模"
            f"（请求数 / prompt_len / max_new_tokens），当前不一致: {briefs}"
        )

    slo_targets = [
        (s.slo_target.ttft_ms, s.slo_target.tpot_ms, s.slo_target.end_to_end_ms)
        for s in series_list
        if s.slo_target is not None
    ]
    if len(set(slo_targets)) > 1:
        raise ValueError(
            "compare-* 要求配置了 SLO 的系列使用相同的 slo_metrics.target，"
            f"当前检测到冲突目标 (ttft_ms, tpot_ms, end_to_end_ms): "
            f"{list(dict.fromkeys(slo_targets))}"
        )


def compute_offered_qps(case_obj: SchedulerCaseRecord) -> float | None:
    """由 arrival_times_ms 反推实测 Offered QPS (req/s)。"""
    arr = case_obj.arrival_times_ms
    if not isinstance(arr, list) or len(arr) < 2:
        return None
    span_ms = max(arr) - min(arr)
    if span_ms <= 0.0:
        return None
    return (len(arr) - 1) * 1000.0 / span_ms


def strip_mrr_token(engine_config: str) -> str:
    """剥离 engine_config 中的 +mrr=X，用于并发扫描下聚合同一策略。"""
    return _MRR_TOKEN_RE.sub("", engine_config)


def simplify_group_labels(raw_keys: Sequence[str]) -> list[str]:
    """对同文件多策略配置提取差异短标签（如 chunked-prefill vs ragged-batch）。"""
    if len(raw_keys) <= 1:
        return list(raw_keys)
    token_lists = [key.split("+") for key in raw_keys]
    shared = set(token_lists[0]).intersection(*token_lists[1:])
    labels: list[str] = []
    for _key, tokens in zip(raw_keys, token_lists):
        diff = [t for t in tokens if t not in shared]
        labels.append("+".join(diff) if diff else "prefill-first")
    if len(set(labels)) != len(labels):
        return list(raw_keys)
    return labels


def _to_interactivity(tpot_ms: float | None) -> float | None:
    if tpot_ms is None or tpot_ms <= 0.0:
        return None
    return 1000.0 / tpot_ms


def build_serving_point(
    case_obj: SchedulerCaseRecord,
    *,
    load_value: float,
    load_label: str,
    offered_qps: float | None,
) -> ServingPoint:
    """从单条 SchedulerCaseRecord 构建标准化的 ServingPoint。"""
    sched = case_obj.schedule
    eff = case_obj.efficiency
    paged = case_obj.memory.kv_cache.paged_cache
    slo = case_obj.slo_metrics

    tpot_p50 = (
        sched.decode_tpot_ms_p50.median if sched.decode_tpot_ms_p50 is not None else None
    )
    tpot_p95 = (
        sched.decode_tpot_ms_p95.median if sched.decode_tpot_ms_p95 is not None else None
    )
    tpot_p99 = (
        sched.decode_tpot_ms_p99.median if sched.decode_tpot_ms_p99 is not None else None
    )
    kv_pool_peak_pct = (
        100.0 * paged.peak_used_blocks / paged.num_blocks
        if paged is not None and paged.num_blocks > 0
        else None
    )
    block_fill_pct = (
        100.0 * paged.mean_block_utilization
        if paged is not None and paged.mean_block_utilization is not None
        else None
    )

    return ServingPoint(
        load_value=load_value,
        load_label=load_label,
        max_running_requests=case_obj.max_running_requests,
        offered_qps=offered_qps,
        workload_id=case_obj.workload_id,
        engine_config=case_obj.engine_config,
        output_tok_s=case_obj.throughput_tok_s.median,
        output_tok_s_std=case_obj.throughput_tok_s.std,
        total_tok_s=(
            case_obj.total_throughput_tok_s.median
            if case_obj.total_throughput_tok_s is not None
            else None
        ),
        req_s=case_obj.throughput_req_s.median,
        ttft_p50=sched.ttft_ms_p50.median,
        ttft_p95=sched.ttft_ms_p95.median,
        ttft_p99=sched.ttft_ms_p99.median if sched.ttft_ms_p99 is not None else None,
        queue_p95=sched.queue_ms_p95.median,
        tpot_p50=tpot_p50,
        tpot_p95=tpot_p95,
        tpot_p99=tpot_p99,
        itl_p50=sched.itl_ms_p50.median,
        itl_p95=sched.itl_ms_p95.median,
        itl_p99=sched.itl_ms_p99.median if sched.itl_ms_p99 is not None else None,
        itl_max=sched.itl_ms_max.median,
        e2e_p50=sched.end_to_end_ms_p50.median,
        e2e_p95=sched.end_to_end_ms_p95.median,
        e2e_p99=(
            sched.end_to_end_ms_p99.median
            if sched.end_to_end_ms_p99 is not None
            else None
        ),
        interactivity_p50=_to_interactivity(tpot_p50),
        interactivity_p95=_to_interactivity(tpot_p95),
        interactivity_p99=_to_interactivity(tpot_p99),
        slo_attainment_pct=(
            100.0 * slo.attainment_rate.median if slo is not None else None
        ),
        goodput_req_s=slo.goodput_req_s.median if slo is not None else None,
        goodput_tok_s=slo.goodput_tok_s.median if slo is not None else None,
        decode_mbu_pct=(
            100.0 * eff.decode_mbu
            if eff is not None and eff.decode_mbu is not None
            else None
        ),
        prefill_mfu_pct=(
            100.0 * eff.prefill_mfu
            if eff is not None and eff.prefill_mfu is not None
            else None
        ),
        gpu_busy_pct=(
            100.0 * case_obj.gpu_time_ratio.median
            if case_obj.gpu_time_ratio is not None
            else None
        ),
        kv_pool_peak_pct=kv_pool_peak_pct,
        block_fill_pct=block_fill_pct,
        peak_allocated_gib=case_obj.memory.peak_allocated_mb / 1024.0,
        peak_reserved_gib=case_obj.memory.peak_reserved_mb / 1024.0,
    )


def extract_grouped_series(
    records: Sequence[SchedulerBenchmarkRecord],
    *,
    labels: Sequence[str] | None,
    group_key_fn: Callable[[SchedulerCaseRecord], str],
    point_fn: Callable[[SchedulerCaseRecord], ServingPoint],
    axis_name: str,
    load_key_fn: Callable[[ServingPoint], int | float],
) -> list[ServingSeries]:
    """按调用方给定的分组键与点构造器提取有序 ServingSeries 并校验实测不变量。"""
    if labels is not None and len(labels) != len(records):
        raise ValueError(
            f"labels 长度 ({len(labels)}) 必须与 records 数量 ({len(records)}) 一致"
        )
    is_multi_record = len(records) > 1
    raw_groups_per_rec: list[dict[str, list[SchedulerCaseRecord]]] = []
    for rec in records:
        grouped: dict[str, list[SchedulerCaseRecord]] = {}
        for case_obj in rec.cases:
            grouped.setdefault(group_key_fn(case_obj), []).append(case_obj)
        raw_groups_per_rec.append(grouped)

    # 多文件对比且各文件单配置相同时优先用 tag 区分，避免超长图例
    all_single_keys = [next(iter(g.keys())) for g in raw_groups_per_rec if len(g) == 1]
    same_single_cfg = (
        is_multi_record
        and len(all_single_keys) == len(records)
        and len(set(all_single_keys)) == 1
        and len({rec.tag for rec in records if rec.tag}) == len(records)
    )
    # 多文件各含单配置且配置不同（无显式 labels）时，提取跨文件差异短名
    diff_single_labels: list[str] | None = None
    if (
        labels is None
        and is_multi_record
        and len(all_single_keys) == len(records)
        and len(set(all_single_keys)) == len(records)
    ):
        diff_single_labels = simplify_group_labels(all_single_keys)

    series_list: list[ServingSeries] = []
    for rec_idx, (rec, grouped) in enumerate(zip(records, raw_groups_per_rec)):
        raw_keys = list(grouped.keys())
        if labels is not None:
            rec_label = labels[rec_idx]
        elif same_single_cfg:
            rec_label = rec.tag
        elif diff_single_labels is not None:
            rec_label = diff_single_labels[rec_idx]
        elif len(raw_keys) == 1:
            rec_label = f"{raw_keys[0]} ({rec.tag})" if rec.tag else raw_keys[0]
        else:
            rec_label = resolve_record_label(rec)

        short_names = simplify_group_labels(raw_keys)
        for key, short_name in zip(raw_keys, short_names):
            group_cases = grouped[key]
            pts = sorted(
                (point_fn(c) for c in group_cases),
                key=lambda p: p.load_value,
            )
            slo_target = next(
                (c.slo_metrics.target for c in group_cases if c.slo_metrics is not None),
                None,
            )
            if len(raw_keys) == 1:
                series_label = rec_label
            elif is_multi_record:
                series_label = f"{rec_label} · {short_name}"
            else:
                series_label = short_name

            # 实测展开不变量：点数 >= 2、横轴扫描档位无重复、静态负载规模一致
            if len(pts) < 2:
                raise ValueError(
                    f"{axis_name} 扫描曲线 {series_label!r} 至少需要 2 个采样点"
                    f"（当前仅 {len(pts)} 个）"
                )
            seen_keys: set[int | float] = set()
            dup_labels: list[str] = []
            for pt in pts:
                lk = load_key_fn(pt)
                if lk in seen_keys:
                    dup_labels.append(pt.load_label)
                seen_keys.add(lk)
            if dup_labels:
                raise ValueError(
                    f"{axis_name} 扫描曲线 {series_label!r} 存在重复的横轴档位 "
                    f"{list(dict.fromkeys(dup_labels))}，"
                    "请确认未混入多组负载或重复配置"
                )
            wl_sigs = {_case_workload_signature(c) for c in group_cases}
            if len(wl_sigs) > 1:
                raise ValueError(
                    f"{axis_name} 扫描曲线 {series_label!r} 内部各档位的静态负载规模"
                    "（请求数 / prompt_len / max_new_tokens）不一致，"
                    "无法作为同一负载扫描曲线"
                )

            series_list.append(
                ServingSeries(
                    label=series_label,
                    points=tuple(pts),
                    slo_target=slo_target,
                )
            )
    return series_list


def compute_serving_kpis(
    series: ServingSeries,
    *,
    total_vram_mb: float | None = None,
) -> ServingHeadlineKpis:
    """从单条 ServingSeries 提炼对齐主流推理基准的 Headline Serving KPIs。"""
    pts = series.points
    peak_out_pt = max(pts, key=lambda p: p.output_tok_s)
    total_vals = [p.total_tok_s for p in pts if p.total_tok_s is not None]
    peak_total_tok_s = max(total_vals) if total_vals else None

    inter_pts = [p for p in pts if p.interactivity_p50 is not None]
    best_inter_pt = (
        max(inter_pts, key=lambda p: p.interactivity_p50 or 0.0) if inter_pts else None
    )

    goodput_pts = [p for p in pts if p.goodput_tok_s is not None]
    peak_gp_pt = (
        max(goodput_pts, key=lambda p: p.goodput_tok_s or 0.0) if goodput_pts else None
    )

    def _max_at_slo(threshold_pct: float) -> tuple[str | None, float | None]:
        passing = [
            p
            for p in pts
            if p.slo_attainment_pct is not None and p.slo_attainment_pct >= threshold_pct
        ]
        if not passing:
            return None, None
        best = max(passing, key=lambda p: p.load_value)
        return best.load_label, best.output_tok_s

    max_load_90, max_tok_90 = _max_at_slo(90.0)
    max_load_99, max_tok_99 = _max_at_slo(99.0)

    mbu_vals = [p.decode_mbu_pct for p in pts if p.decode_mbu_pct is not None]
    mfu_vals = [p.prefill_mfu_pct for p in pts if p.prefill_mfu_pct is not None]
    peak_vram_gib = max(p.peak_allocated_gib for p in pts)
    peak_vram_pct = (
        100.0 * peak_vram_gib / (total_vram_mb / 1024.0)
        if total_vram_mb is not None and total_vram_mb > 0.0
        else None
    )

    return ServingHeadlineKpis(
        series_label=series.label,
        peak_output_tok_s=peak_out_pt.output_tok_s,
        peak_output_load_label=peak_out_pt.load_label,
        peak_total_tok_s=peak_total_tok_s,
        best_interactivity_p50=(
            best_inter_pt.interactivity_p50 if best_inter_pt is not None else None
        ),
        best_interactivity_load_label=(
            best_inter_pt.load_label if best_inter_pt is not None else None
        ),
        peak_goodput_tok_s=(peak_gp_pt.goodput_tok_s if peak_gp_pt is not None else None),
        peak_goodput_req_s=(peak_gp_pt.goodput_req_s if peak_gp_pt is not None else None),
        peak_goodput_load_label=(
            peak_gp_pt.load_label if peak_gp_pt is not None else None
        ),
        interactivity_at_peak_goodput=(
            peak_gp_pt.interactivity_p50 if peak_gp_pt is not None else None
        ),
        max_load_at_90_slo=max_load_90,
        max_tok_s_at_90_slo=max_tok_90,
        max_load_at_99_slo=max_load_99,
        max_tok_s_at_99_slo=max_tok_99,
        peak_decode_mbu_pct=max(mbu_vals) if mbu_vals else None,
        peak_prefill_mfu_pct=max(mfu_vals) if mfu_vals else None,
        peak_vram_gib=peak_vram_gib,
        peak_vram_pct=peak_vram_pct,
    )


def _format_gpu_labels(records: Sequence[SchedulerBenchmarkRecord]) -> list[str]:
    gpu_labels: list[str] = []
    for r in records:
        gpu = r.env.get("gpu")
        if not gpu:
            continue
        vram_mb = r.env.get("total_memory_mb")
        label = (
            f"{gpu} ({vram_mb / 1024.0:.1f} GiB)"
            if isinstance(vram_mb, int | float) and vram_mb > 0
            else str(gpu)
        )
        if label not in gpu_labels:
            gpu_labels.append(label)
    return gpu_labels


def extract_total_vram_mb(records: Sequence[SchedulerBenchmarkRecord]) -> float | None:
    """提取统一物理显存容量 (MiB)；跨卡多显存对比时返回 None 避免分母失真。"""
    vrams = {
        float(raw)
        for r in records
        if isinstance((raw := r.env.get("total_memory_mb")), int | float) and raw > 0
    }
    if len(vrams) != 1:
        return None
    return next(iter(vrams))


def shared_slo_target(series_list: Sequence[ServingSeries]) -> SloTargetRecord | None:
    """返回首条配置了 SLO 目标的 SloTargetRecord。"""
    for s in series_list:
        if s.slo_target is not None:
            return s.slo_target
    return None


def resolve_serving_suite_display(
    suite_name: str,
    *,
    kind: ServingSweepKind,
) -> ServingSuiteDisplay:
    """将 YAML suite 标识映射为报告展示层的场景名称与负载模型。"""
    standard = _STANDARD_SERVING_SUITE_DISPLAYS.get(suite_name)
    if standard is not None:
        return standard
    load_model = (
        "Closed-Loop (mrr)" if kind == "concurrency" else "Open-Loop (Poisson QPS)"
    )
    return ServingSuiteDisplay(
        table_label=f"`{suite_name}`",
        section_heading=f"`{suite_name}`",
        load_model_label=load_model,
    )


def _extract_single_suite_name(
    records: Sequence[SchedulerBenchmarkRecord],
) -> str | None:
    suite_names = list(
        dict.fromkeys(
            str(r.suite["name"])
            for r in records
            if isinstance(r.suite, dict) and r.suite.get("name")
        )
    )
    return suite_names[0] if len(suite_names) == 1 else None


def resolve_suite_title_prefix(records: Sequence[SchedulerBenchmarkRecord]) -> str:
    """生成图表主标题与报告 H1 的模型前缀（标准发布套件不重复附加 `[suite]`）。"""
    model_name = records[0].model.model or "Model"
    suite_name = _extract_single_suite_name(records)
    if suite_name is not None and suite_name not in _STANDARD_SERVING_SUITE_DISPLAYS:
        return f"{model_name} [{suite_name}]"
    return model_name


def format_serving_subtitle(
    records: Sequence[SchedulerBenchmarkRecord],
    sweep_desc: str,
) -> str:
    """组装图表环境副标题（GPU / 模型 / 扫描口径 / warmup & repeats / dirty）。"""
    rec = records[0]
    parts: list[str] = []
    gpu_labels = _format_gpu_labels(records)
    if gpu_labels:
        parts.append(" vs ".join(gpu_labels))
    dtype_name = rec.model.dtype.removeprefix("torch.")
    parts.append(f"{rec.model.model} ({dtype_name})")
    primary_case = extract_primary_case(rec)
    warmup = rec.config.get("warmup", primary_case.warmup)
    repeats = rec.config.get("repeats", primary_case.repeats)
    parts.append(f"{sweep_desc} · median (warmup={warmup}, repeats={repeats})")
    if any(r.git.get("dirty") for r in records):
        parts.append("* dirty git tree")
    return "  |  ".join(parts)


# ============================================================================
# 2. 低层共享绘图表元（单系列 vs 多系列显式分离，零 is_single 分支）
# ============================================================================


def annotate_pareto_points_single(
    ax: Axes,
    xs: Sequence[float],
    ys: Sequence[float],
    point_labels: Sequence[str],
    *,
    placement: Literal["above_right", "below_envelope"],
    color: str = "#2c3e50",
    fontsize: float = 7.2,
) -> None:
    """在单系列 Pareto 曲线的包络外侧标注扫描档位（如 mrr=1..32）。"""
    pill = {
        "boxstyle": "round,pad=0.14",
        "facecolor": "white",
        "edgecolor": "none",
        "alpha": 0.78,
    }
    n_pts = len(xs)
    for idx, (x_val, y_val, text) in enumerate(zip(xs, ys, point_labels)):
        if placement == "above_right":
            if idx == n_pts - 1 and n_pts > 1:
                dx, dy, ha, va = 0, 8, "center", "bottom"
            else:
                dx, dy, ha, va = 5, 5, "left", "bottom"
        else:
            if idx == 0 and n_pts > 1:
                dx, dy, ha, va = -3, -10, "right", "top"
            elif idx == n_pts - 1 and n_pts > 1:
                dx, dy, ha, va = 4, -10, "center", "top"
            else:
                dx, dy, ha, va = 3, -10, "left", "top"
        ax.annotate(
            text,
            xy=(x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=fontsize,
            color=color,
            bbox=pill,
        )


def annotate_pareto_points_multi(
    ax: Axes,
    curves: Sequence[tuple[Sequence[float], Sequence[float], Sequence[str], str]],
    *,
    orientation: Literal["interactivity", "latency"],
    fontsize: float = 6.7,
) -> None:
    """在多系列 Pareto 图上为每条曲线保留 mrr 标记，并按包络内外方向错位防重叠。"""
    if not curves:
        return
    pill = {
        "boxstyle": "round,pad=0.12",
        "facecolor": "white",
        "edgecolor": "none",
        "alpha": 0.80,
    }
    # 按曲线位置排序：上方/右上曲线向外上方偏移，下方/左下曲线向外下方偏移
    if orientation == "interactivity":
        scores = [
            sum(xs) / max(len(xs), 1) + 0.1 * sum(ys) / max(len(ys), 1)
            for xs, ys, _, _ in curves
        ]
    else:
        scores = [sum(ys) / max(len(ys), 1) for _, ys, _, _ in curves]

    order = sorted(range(len(curves)), key=lambda i: scores[i])
    rank_of = {orig_idx: r for r, orig_idx in enumerate(order)}
    n_curves = len(curves)

    for c_idx, (xs, ys, pt_labels, color) in enumerate(curves):
        rank = rank_of[c_idx]
        is_upper = rank >= n_curves // 2
        n_pts = len(xs)
        for p_idx, (x_val, y_val, text) in enumerate(zip(xs, ys, pt_labels)):
            if orientation == "interactivity":
                if is_upper:
                    if p_idx == n_pts - 1 and n_pts > 1:
                        dx, dy, ha, va = 0, 8, "center", "bottom"
                    else:
                        dx, dy, ha, va = 5, 5, "left", "bottom"
                else:
                    if p_idx == 0 and n_pts > 1:
                        dx, dy, ha, va = -6, -1, "right", "center"
                    else:
                        dx, dy, ha, va = -5, -8, "right", "top"
            else:
                if is_upper:
                    if p_idx == 0 and n_pts > 1:
                        dx, dy, ha, va = -6, 3, "right", "bottom"
                    elif p_idx == 1 and n_pts > 2:
                        dx, dy, ha, va = 0, 9, "center", "bottom"
                    else:
                        dx, dy, ha, va = -4, 7, "right", "bottom"
                else:
                    if p_idx == 0 and n_pts > 1:
                        dx, dy, ha, va = 4, -9, "left", "top"
                    elif p_idx == n_pts - 1 and n_pts > 1:
                        dx, dy, ha, va = 4, -10, "center", "top"
                    else:
                        dx, dy, ha, va = 4, -9, "left", "top"
            ax.annotate(
                text,
                xy=(x_val, y_val),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=fontsize,
                color=color,
                bbox=pill,
            )


def plot_single_latency_panel(
    ax: Axes,
    series: ServingSeries,
    *,
    x_getter: str,
    metric_prefix: str,
    slo_threshold: float | None = None,
    slo_label: str = "",
    queue_overlay: bool = False,
    itl_overlay: bool = False,
    annotate_load: bool = False,
) -> None:
    """单系列全分位（P50 / P95 / P99 + 尾带）延迟子图；开启 ITL 叠加时启用独立右轴。"""
    pts = series.points
    xs = [float(getattr(p, x_getter)) for p in pts]
    p50_vals = [getattr(p, f"{metric_prefix}_p50") for p in pts]
    p95_vals = [getattr(p, f"{metric_prefix}_p95") for p in pts]
    p99_vals = [getattr(p, f"{metric_prefix}_p99") for p in pts]
    metric_label = metric_prefix.upper()

    upper_band = [p99 if p99 is not None else p95 for p95, p99 in zip(p95_vals, p99_vals)]
    band = [
        (x, lo, hi)
        for x, lo, hi in zip(xs, p50_vals, upper_band)
        if lo is not None and hi is not None
    ]
    if len(band) >= 2:
        ax.fill_between(
            [t[0] for t in band],
            [t[1] for t in band],
            [t[2] for t in band],
            color="#e74c3c",
            alpha=0.10,
            linewidth=0.0,
        )

    pct_map: dict[PercentileChoice, list[float | None]] = {
        "p50": p50_vals,
        "p95": p95_vals,
        "p99": p99_vals,
    }
    for pct_key in ("p50", "p95", "p99"):
        ls, marker, pct_name, color = PCT_STYLES[pct_key]
        valid = [
            (x, v, p.load_label)
            for x, v, p in zip(xs, pct_map[pct_key], pts)
            if v is not None
        ]
        if not valid:
            continue
        vx = [t[0] for t in valid]
        vy = [t[1] for t in valid]
        ax.plot(
            vx,
            vy,
            linestyle=ls,
            marker=marker,
            markersize=5.2 if pct_key == "p50" else 4.6,
            linewidth=2.0 if pct_key == "p50" else 1.6,
            color=color,
            label=f"{metric_label} {pct_name}",
        )
        if annotate_load and pct_key == "p50":
            annotate_pareto_points_single(
                ax,
                vx,
                vy,
                [t[2] for t in valid],
                placement="below_envelope",
                color="#34495e",
            )

    if queue_overlay:
        q_vals = [p.queue_p95 for p in pts]
        if any(q > 0.0 for q in q_vals):
            ax.plot(
                xs,
                q_vals,
                linestyle="-.",
                marker="x",
                markersize=4.5,
                linewidth=1.3,
                color="#7f8c8d",
                alpha=0.85,
                label="Queue P95",
            )

    if slo_threshold is not None:
        ax.axhline(
            slo_threshold,
            color="#c0392b",
            linestyle="--",
            linewidth=1.4,
            alpha=0.9,
            label=slo_label or f"SLO <= {slo_threshold:.0f}",
        )
        ax.axhspan(0.0, slo_threshold, color="#2ecc71", alpha=0.04, zorder=0)

    if itl_overlay:
        ax_itl = ax.twinx()
        itl_valid = [
            (x, p.itl_p99 if p.itl_p99 is not None else p.itl_p95)
            for x, p in zip(xs, pts)
        ]
        itl_lbl = (
            "ITL P99 (ms)" if any(p.itl_p99 is not None for p in pts) else "ITL P95 (ms)"
        )
        ax_itl.plot(
            [t[0] for t in itl_valid],
            [t[1] for t in itl_valid],
            color="#8e44ad",
            linestyle="-.",
            marker="d",
            markersize=4.5,
            linewidth=1.5,
            alpha=0.88,
            label=itl_lbl,
        )
        left_vals = [
            v for vals in (p50_vals, p95_vals, p99_vals) for v in vals if v is not None
        ]
        if slo_threshold is not None:
            left_vals.append(slo_threshold)
        ax.margins(x=0.14)
        ax.set_ylim(0.0, max(max(left_vals, default=0.0) * 1.52, 1.0))
        itl_max_val = max((t[1] for t in itl_valid), default=0.0)
        ax_itl.set_ylim(0.0, max(itl_max_val * 1.36, 1.0))
        ax_itl.set_ylabel("ITL (ms)", color="#8e44ad")
        ax_itl.tick_params(axis="y", labelcolor="#8e44ad")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_itl.get_legend_handles_labels()
        ax.legend(
            h1 + h2,
            l1 + l2,
            fontsize=7.4,
            loc="upper left",
            ncol=2,
            framealpha=0.90,
        )
        return

    ax.margins(x=0.14, y=0.22)
    _, y_top = ax.get_ylim()
    if annotate_load and y_top > 0.0:
        ax.set_ylim(bottom=-0.06 * y_top, top=y_top)
        ax.set_yticks([t for t in ax.get_yticks() if 0.0 <= t <= y_top])
    else:
        ax.set_ylim(bottom=0.0, top=max(y_top, 1.0))
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.88)


def plot_compare_latency_panel(
    ax: Axes,
    series_list: Sequence[ServingSeries],
    *,
    x_getter: str,
    metric_prefix: str,
    percentile: PercentileChoice,
    slo_threshold: float | None = None,
    slo_label: str = "",
    annotate_load: bool = False,
) -> None:
    """多系列延迟子图：每条曲线主画指定分位 + 淡色 P50→P99 尾带，可选保留 mrr 标注。"""
    pct_name = percentile.upper()
    annotated_curves: list[
        tuple[Sequence[float], Sequence[float], Sequence[str], str]
    ] = []

    for s_idx, series in enumerate(series_list):
        color = SERIES_PALETTE[s_idx % len(SERIES_PALETTE)]
        marker = SERIES_MARKERS[s_idx % len(SERIES_MARKERS)]
        pts = series.points
        xs = [float(getattr(p, x_getter)) for p in pts]
        p50_vals = [getattr(p, f"{metric_prefix}_p50") for p in pts]
        p95_vals = [getattr(p, f"{metric_prefix}_p95") for p in pts]
        p99_vals = [getattr(p, f"{metric_prefix}_p99") for p in pts]

        upper_band = [
            p99 if p99 is not None else p95 for p95, p99 in zip(p95_vals, p99_vals)
        ]
        band = [
            (x, lo, hi)
            for x, lo, hi in zip(xs, p50_vals, upper_band)
            if lo is not None and hi is not None
        ]
        if len(band) >= 2:
            ax.fill_between(
                [t[0] for t in band],
                [t[1] for t in band],
                [t[2] for t in band],
                color=color,
                alpha=0.08,
                linewidth=0.0,
            )

        vals = [getattr(p, f"{metric_prefix}_{percentile}") for p in pts]
        valid = [(x, v, p.load_label) for x, v, p in zip(xs, vals, pts) if v is not None]
        if not valid:
            continue
        vx = [t[0] for t in valid]
        vy = [t[1] for t in valid]
        ax.plot(
            vx,
            vy,
            linestyle="-",
            marker=marker,
            markersize=5.4,
            linewidth=2.0,
            color=color,
            label=f"{series.label} ({pct_name})",
        )
        if annotate_load:
            annotated_curves.append((vx, vy, [t[2] for t in valid], color))

    if annotate_load and annotated_curves:
        annotate_pareto_points_multi(ax, annotated_curves, orientation="latency")

    if slo_threshold is not None:
        ax.axhline(
            slo_threshold,
            color="#c0392b",
            linestyle="--",
            linewidth=1.4,
            alpha=0.9,
            label=slo_label or f"SLO <= {slo_threshold:.0f}",
        )
        ax.axhspan(0.0, slo_threshold, color="#2ecc71", alpha=0.04, zorder=0)

    ax.margins(x=0.18 if annotate_load else 0.12, y=0.26)
    _, y_top = ax.get_ylim()
    if annotate_load and y_top > 0.0:
        ax.set_ylim(bottom=-0.065 * y_top, top=y_top)
        ax.set_yticks([t for t in ax.get_yticks() if 0.0 <= t <= y_top])
    else:
        ax.set_ylim(bottom=0.0, top=max(y_top, 1.0))
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.90, ncol=2)


def plot_single_efficiency_and_memory(
    ax: Axes,
    series: ServingSeries,
    *,
    xlabel: str,
    total_vram_mb: float | None,
    title: str = "4. Hardware Efficiency & Memory Scaling",
) -> None:
    """单系列硬件屋顶线利用率（MBU/MFU/Busy/KV Pool）与显存扩展。"""
    ax_mem = ax.twinx()
    pts = series.points
    xs = [p.load_value for p in pts]
    eff_specs = (
        ("decode_mbu_pct", "Decode MBU (%)", "#16a085", "o", "-"),
        ("prefill_mfu_pct", "Prefill MFU (%)", "#e67e22", "s", "-"),
        ("gpu_busy_pct", "GPU Busy (%)", "#27ae60", "^", "--"),
        ("kv_pool_peak_pct", "KV Pool Peak (%)", "#8e44ad", "D", ":"),
    )
    for attr, label, color, marker, ls in eff_specs:
        valid = [
            (x, getattr(p, attr)) for x, p in zip(xs, pts) if getattr(p, attr) is not None
        ]
        if not valid:
            continue
        ax.plot(
            [t[0] for t in valid],
            [t[1] for t in valid],
            color=color,
            marker=marker,
            linestyle=ls,
            markersize=5.0,
            linewidth=1.8,
            label=label,
        )
    ax_mem.plot(
        xs,
        [p.peak_allocated_gib for p in pts],
        color="#34495e",
        marker="x",
        linestyle="--",
        markersize=5.5,
        linewidth=1.7,
        label="Peak Alloc (GiB)",
    )
    _finalize_efficiency_axes(
        ax,
        ax_mem,
        peak_mem=max(p.peak_allocated_gib for p in pts),
        total_vram_mb=total_vram_mb,
        xlabel=xlabel,
        title=title,
        legend_ncol=3,
    )


def plot_compare_efficiency_and_memory(
    ax: Axes,
    series_list: Sequence[ServingSeries],
    *,
    xlabel: str,
    total_vram_mb: float | None,
    title: str = "4. Hardware Efficiency & Memory Scaling",
) -> None:
    """多系列硬件带宽利用率（Decode MBU）与显存容量扩展对比。"""
    ax_mem = ax.twinx()
    for s_idx, series in enumerate(series_list):
        color = SERIES_PALETTE[s_idx % len(SERIES_PALETTE)]
        marker = SERIES_MARKERS[s_idx % len(SERIES_MARKERS)]
        pts = series.points
        xs = [p.load_value for p in pts]
        mbu_valid = [
            (x, p.decode_mbu_pct) for x, p in zip(xs, pts) if p.decode_mbu_pct is not None
        ]
        if mbu_valid:
            ax.plot(
                [t[0] for t in mbu_valid],
                [t[1] for t in mbu_valid],
                color=color,
                marker=marker,
                linestyle="-",
                markersize=5.0,
                linewidth=1.8,
                label=f"{series.label} MBU (%)",
            )
        else:
            busy_valid = [
                (x, p.gpu_busy_pct) for x, p in zip(xs, pts) if p.gpu_busy_pct is not None
            ]
            if busy_valid:
                ax.plot(
                    [t[0] for t in busy_valid],
                    [t[1] for t in busy_valid],
                    color=color,
                    marker=marker,
                    linestyle="-",
                    markersize=5.0,
                    linewidth=1.8,
                    label=f"{series.label} Busy (%)",
                )
        ax_mem.plot(
            xs,
            [p.peak_allocated_gib for p in pts],
            color=color,
            marker=marker,
            linestyle="--",
            markersize=4.6,
            linewidth=1.4,
            alpha=0.82,
            label=f"{series.label} VRAM (GiB)",
        )
    peak_mem = max(p.peak_allocated_gib for s in series_list for p in s.points)
    _finalize_efficiency_axes(
        ax,
        ax_mem,
        peak_mem=peak_mem,
        total_vram_mb=total_vram_mb,
        xlabel=xlabel,
        title=title,
        legend_ncol=2,
    )


def _finalize_efficiency_axes(
    ax: Axes,
    ax_mem: Axes,
    *,
    peak_mem: float,
    total_vram_mb: float | None,
    xlabel: str,
    title: str,
    legend_ncol: int,
) -> None:
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.margins(x=0.10)
    ax_mem.set_ylim(0.0, max(peak_mem * 1.42, 0.5))
    mem_ylabel = (
        f"Peak Allocated Memory (GiB / {total_vram_mb / 1024.0:.1f} GiB)"
        if total_vram_mb is not None and total_vram_mb > 0.0
        else "Peak Allocated Memory (GiB)"
    )
    ax_mem.set_ylabel(mem_ylabel, color="#34495e")
    ax_mem.tick_params(axis="y", labelcolor="#34495e")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_mem.get_legend_handles_labels()
    if h1 or h2:
        ax.legend(
            h1 + h2,
            l1 + l2,
            fontsize=7.3,
            loc="upper center",
            ncol=legend_ncol,
            framealpha=0.90,
        )
    style_axis(
        ax,
        title=title,
        xlabel=xlabel,
        ylabel="Utilization (%)",
        title_size=10.5,
    )


def _decorate_slo_attainment_axis(
    ax: Axes,
    ax_right: Axes,
    *,
    max_left: float,
    xlabel: str,
    title: str,
) -> None:
    ax_right.axhline(90.0, color="#27ae60", linestyle=":", linewidth=1.1, alpha=0.65)
    ax_right.axhline(99.0, color="#1e8449", linestyle=":", linewidth=1.0, alpha=0.55)
    ax_right.text(
        0.99,
        99.5,
        "99% SLO",
        transform=ax_right.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=6.8,
        color="#1e8449",
        alpha=0.85,
    )
    ax_right.text(
        0.99,
        89.0,
        "90% SLO",
        transform=ax_right.get_yaxis_transform(),
        ha="right",
        va="top",
        fontsize=6.8,
        color="#27ae60",
        alpha=0.85,
    )
    ax.set_ylim(0.0, max(max_left * 1.38, 1.0))
    ax.margins(x=0.10)
    ax_right.set_ylim(-4.0, 138.0)
    ax_right.set_yticks([0, 20, 40, 60, 80, 100])
    ax_right.set_ylabel("SLO Attainment (%)", color="#27ae60")
    ax_right.tick_params(axis="y", labelcolor="#27ae60")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_right.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        fontsize=7.3,
        loc="upper center",
        ncol=2,
        framealpha=0.90,
    )
    style_axis(
        ax,
        title=title,
        xlabel=xlabel,
        ylabel="Throughput / Goodput (tok/s)",
        title_size=10.5,
    )


def plot_single_goodput_and_slo(
    ax: Axes,
    series: ServingSeries,
    *,
    xlabel: str,
    title: str = "3. Goodput & SLO Attainment Knee",
) -> None:
    """单系列 Goodput 倒 U 拐点与 SLO Attainment (%) 曲线（无 SLO 时优雅降级）。"""
    pts = series.points
    has_slo = any(
        p.goodput_tok_s is not None and p.slo_attainment_pct is not None for p in pts
    )
    ax_right = ax.twinx()
    xs = [p.load_value for p in pts]
    if not has_slo:
        ax.plot(
            xs,
            [p.output_tok_s for p in pts],
            color="#2980b9",
            marker="o",
            linewidth=2.0,
            label="Output Throughput",
        )
        ax_right.plot(
            xs,
            [p.req_s for p in pts],
            color="#16a085",
            marker="s",
            linestyle="--",
            linewidth=1.5,
            label="Request Throughput",
        )
        ax.set_ylim(0.0, max(max(p.output_tok_s for p in pts) * 1.32, 1.0))
        ax_right.set_ylim(0.0, max(max(p.req_s for p in pts) * 1.32, 1.0))
        ax_right.set_ylabel("Request Throughput (req/s)", color="#34495e")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_right.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper left", framealpha=0.90)
        style_axis(
            ax,
            title="3. Throughput Scaling (No SLO Configured)",
            xlabel=xlabel,
            ylabel="Output Throughput (tok/s)",
            title_size=10.5,
        )
        return

    raw_out = [p.output_tok_s for p in pts]
    ax.plot(
        xs,
        raw_out,
        color="#7f8c8d",
        linestyle="--",
        marker="o",
        markersize=4.5,
        linewidth=1.5,
        label="Raw Throughput (tok/s)",
    )
    gp_valid = [
        (p.load_value, p.goodput_tok_s, p.load_label)
        for p in pts
        if p.goodput_tok_s is not None
    ]
    if gp_valid:
        ax.plot(
            [t[0] for t in gp_valid],
            [t[1] for t in gp_valid],
            color="#2980b9",
            linestyle="-",
            marker="o",
            markersize=5.8,
            linewidth=2.3,
            label="Goodput (tok/s)",
        )
        best_x, best_y, best_lbl = max(gp_valid, key=lambda t: t[1])
        ax.scatter(
            [best_x],
            [best_y],
            marker="*",
            s=160,
            color="#e74c3c",
            zorder=5,
            label=f"Peak Goodput ({best_y:.0f} @ {best_lbl})",
        )
    att_valid = [
        (p.load_value, p.slo_attainment_pct)
        for p in pts
        if p.slo_attainment_pct is not None
    ]
    if att_valid:
        ax_right.plot(
            [t[0] for t in att_valid],
            [t[1] for t in att_valid],
            color="#27ae60",
            linestyle="-.",
            marker="^",
            markersize=5.2,
            linewidth=1.9,
            label="SLO Attainment (%)",
        )
    max_left = max([*raw_out, *(t[1] for t in gp_valid)], default=1.0)
    _decorate_slo_attainment_axis(
        ax, ax_right, max_left=max_left, xlabel=xlabel, title=title
    )


def plot_compare_goodput_and_slo(
    ax: Axes,
    series_list: Sequence[ServingSeries],
    *,
    xlabel: str,
    title: str = "3. Goodput & SLO Attainment Knee",
) -> None:
    """多系列 Goodput 峰值与 SLO Attainment (%) 对比曲线。"""
    has_slo = any(
        p.goodput_tok_s is not None and p.slo_attainment_pct is not None
        for s in series_list
        for p in s.points
    )
    ax_right = ax.twinx()
    if not has_slo:
        for s_idx, series in enumerate(series_list):
            color = SERIES_PALETTE[s_idx % len(SERIES_PALETTE)]
            marker = SERIES_MARKERS[s_idx % len(SERIES_MARKERS)]
            pts = series.points
            xs = [p.load_value for p in pts]
            ax.plot(
                xs,
                [p.output_tok_s for p in pts],
                color=color,
                marker=marker,
                linewidth=2.0,
                label=f"{series.label} tok/s",
            )
            ax_right.plot(
                xs,
                [p.req_s for p in pts],
                color=color,
                marker=marker,
                linestyle="--",
                linewidth=1.4,
                alpha=0.80,
                label=f"{series.label} req/s",
            )
        max_out = max(p.output_tok_s for s in series_list for p in s.points)
        max_req = max(p.req_s for s in series_list for p in s.points)
        ax.set_ylim(0.0, max(max_out * 1.34, 1.0))
        ax_right.set_ylim(0.0, max(max_req * 1.34, 1.0))
        ax_right.set_ylabel("Request Throughput (req/s)", color="#34495e")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_right.get_legend_handles_labels()
        ax.legend(
            h1 + h2, l1 + l2, fontsize=7.3, loc="upper left", ncol=2, framealpha=0.90
        )
        style_axis(
            ax,
            title="3. Throughput Scaling (No SLO Configured)",
            xlabel=xlabel,
            ylabel="Output Throughput (tok/s)",
            title_size=10.5,
        )
        return

    left_vals: list[float] = []
    for s_idx, series in enumerate(series_list):
        color = SERIES_PALETTE[s_idx % len(SERIES_PALETTE)]
        marker = SERIES_MARKERS[s_idx % len(SERIES_MARKERS)]
        pts = series.points
        gp_valid = [
            (p.load_value, p.goodput_tok_s) for p in pts if p.goodput_tok_s is not None
        ]
        att_valid = [
            (p.load_value, p.slo_attainment_pct)
            for p in pts
            if p.slo_attainment_pct is not None
        ]
        if gp_valid:
            left_vals.extend(t[1] for t in gp_valid)
            ax.plot(
                [t[0] for t in gp_valid],
                [t[1] for t in gp_valid],
                color=color,
                marker=marker,
                linestyle="-",
                markersize=5.4,
                linewidth=2.0,
                label=f"{series.label} Goodput",
            )
            bx, by = max(gp_valid, key=lambda t: t[1])
            ax.scatter([bx], [by], marker="*", s=135, color=color, zorder=5)
        if att_valid:
            ax_right.plot(
                [t[0] for t in att_valid],
                [t[1] for t in att_valid],
                color=color,
                marker=marker,
                linestyle="--",
                markersize=4.4,
                linewidth=1.4,
                alpha=0.82,
                label=f"{series.label} SLO (%)",
            )
    _decorate_slo_attainment_axis(
        ax,
        ax_right,
        max_left=max(left_vals, default=1.0),
        xlabel=xlabel,
        title=title,
    )


def plot_single_throughput_and_e2e(
    ax: Axes,
    series: ServingSeries,
    *,
    xlabel: str,
    slo_e2e_ms: float | None,
    title: str = "4. Throughput Scaling & E2E Tail Latency",
) -> None:
    """单系列吞吐（Output & Total）与端到端尾延迟（E2E P50 / P95 / P99）。"""
    ax_e2e = ax.twinx()
    pts = series.points
    xs = [p.load_value for p in pts]
    ax.plot(
        xs,
        [p.output_tok_s for p in pts],
        color="#2980b9",
        marker="o",
        linewidth=2.0,
        label="Output tok/s",
    )
    tot_valid = [(p.load_value, p.total_tok_s) for p in pts if p.total_tok_s is not None]
    if tot_valid:
        ax.plot(
            [t[0] for t in tot_valid],
            [t[1] for t in tot_valid],
            color="#16a085",
            marker="s",
            linestyle="--",
            linewidth=1.7,
            label="Total (in+out) tok/s",
        )
    ax_e2e.plot(
        xs,
        [p.e2e_p50 for p in pts],
        color="#e67e22",
        marker="^",
        linestyle="-",
        markersize=4.8,
        linewidth=1.6,
        label="E2E P50 (ms)",
    )
    ax_e2e.plot(
        xs,
        [p.e2e_p95 for p in pts],
        color="#d35400",
        marker="v",
        linestyle="--",
        markersize=4.5,
        linewidth=1.4,
        label="E2E P95 (ms)",
    )
    e2e_p99 = [(p.load_value, p.e2e_p99) for p in pts if p.e2e_p99 is not None]
    if e2e_p99:
        ax_e2e.plot(
            [t[0] for t in e2e_p99],
            [t[1] for t in e2e_p99],
            color="#c0392b",
            marker="D",
            linestyle=":",
            markersize=4.2,
            linewidth=1.4,
            label="E2E P99 (ms)",
        )
    if slo_e2e_ms is not None:
        ax_e2e.axhline(
            slo_e2e_ms,
            color="#c0392b",
            linestyle="--",
            linewidth=1.3,
            label=f"SLO E2E <= {slo_e2e_ms:.0f} ms",
        )

    tp_max = max([p.output_tok_s for p in pts] + [t[1] for t in tot_valid], default=1.0)
    e2e_vals = (
        [p.e2e_p50 for p in pts] + [p.e2e_p95 for p in pts] + [t[1] for t in e2e_p99]
    )
    if slo_e2e_ms is not None:
        e2e_vals.append(slo_e2e_ms)
    ax.set_ylim(0.0, max(tp_max * 1.34, 1.0))
    ax.margins(x=0.10)
    ax_e2e.set_ylim(0.0, max(max(e2e_vals, default=1.0) * 1.34, 1.0))
    ax_e2e.set_ylabel("End-to-End Latency (ms)", color="#c0392b")
    ax_e2e.tick_params(axis="y", labelcolor="#c0392b")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_e2e.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.3, loc="upper left", ncol=2, framealpha=0.90)
    style_axis(
        ax, title=title, xlabel=xlabel, ylabel="Throughput (tok/s)", title_size=10.5
    )


def plot_compare_throughput_and_e2e(
    ax: Axes,
    series_list: Sequence[ServingSeries],
    *,
    xlabel: str,
    percentile: PercentileChoice,
    slo_e2e_ms: float | None,
    title: str = "4. Throughput Scaling & E2E Tail Latency",
) -> None:
    """多系列吞吐（Output tok/s）与指定分位端到端延迟对比。"""
    ax_e2e = ax.twinx()
    pct_name = percentile.upper()
    tp_vals: list[float] = []
    e2e_vals: list[float] = []

    for s_idx, series in enumerate(series_list):
        color = SERIES_PALETTE[s_idx % len(SERIES_PALETTE)]
        marker = SERIES_MARKERS[s_idx % len(SERIES_MARKERS)]
        pts = series.points
        xs = [p.load_value for p in pts]
        outs = [p.output_tok_s for p in pts]
        tp_vals.extend(outs)
        ax.plot(
            xs,
            outs,
            color=color,
            marker=marker,
            linestyle="-",
            linewidth=1.9,
            label=f"{series.label} tok/s",
        )
        e2e_valid = [
            (x, v)
            for x, p in zip(xs, pts)
            if (v := getattr(p, f"e2e_{percentile}")) is not None
        ]
        if e2e_valid:
            e2e_vals.extend(t[1] for t in e2e_valid)
            ax_e2e.plot(
                [t[0] for t in e2e_valid],
                [t[1] for t in e2e_valid],
                color=color,
                marker=marker,
                linestyle="--",
                markersize=4.4,
                linewidth=1.4,
                alpha=0.82,
                label=f"{series.label} E2E {pct_name}",
            )

    if slo_e2e_ms is not None:
        e2e_vals.append(slo_e2e_ms)
        ax_e2e.axhline(
            slo_e2e_ms,
            color="#c0392b",
            linestyle="--",
            linewidth=1.3,
            label=f"SLO E2E <= {slo_e2e_ms:.0f} ms",
        )

    ax.set_ylim(0.0, max(max(tp_vals, default=1.0) * 1.34, 1.0))
    ax.margins(x=0.10)
    ax_e2e.set_ylim(0.0, max(max(e2e_vals, default=1.0) * 1.34, 1.0))
    ax_e2e.set_ylabel("End-to-End Latency (ms)", color="#c0392b")
    ax_e2e.tick_params(axis="y", labelcolor="#c0392b")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_e2e.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.3, loc="upper left", ncol=2, framealpha=0.90)
    style_axis(
        ax, title=title, xlabel=xlabel, ylabel="Throughput (tok/s)", title_size=10.5
    )


# ============================================================================
# 3. 共享 Markdown 报告渲染
# ============================================================================


def _fmt_opt(val: float | None, fmt: str = "{:.1f}", default: str = "—") -> str:
    return fmt.format(val) if val is not None else default


def format_slo_spec_text(slo: SloTargetRecord | None) -> str:
    if slo is None:
        return "未配置"
    parts: list[str] = []
    if slo.ttft_ms is not None:
        parts.append(f"TTFT ≤ `{slo.ttft_ms:.0f} ms`")
    if slo.tpot_ms is not None:
        parts.append(
            f"TPOT ≤ `{slo.tpot_ms:.0f} ms/tok` (≥ `{1000.0 / slo.tpot_ms:.1f} tok/s/user`)"
        )
    if slo.end_to_end_ms is not None:
        parts.append(f"E2E ≤ `{slo.end_to_end_ms:.0f} ms`")
    return " · ".join(parts) if parts else "未配置"


def format_serving_kpi_cells(kpi: ServingHeadlineKpis) -> list[str]:
    """将单条 `ServingHeadlineKpis` 格式化为统一口径的 Markdown 指标列单元格。"""
    peak_out_cell = f"{kpi.peak_output_tok_s:.1f} (`{kpi.peak_output_load_label}`)"
    best_inter_cell = (
        f"{kpi.best_interactivity_p50:.1f} (`{kpi.best_interactivity_load_label}`)"
        if kpi.best_interactivity_p50 is not None
        else "—"
    )
    peak_gp_cell = (
        f"{kpi.peak_goodput_tok_s:.1f} (`{kpi.peak_goodput_load_label}`)"
        if kpi.peak_goodput_tok_s is not None
        else "—"
    )
    slo90_cell = (
        f"`{kpi.max_load_at_90_slo}` ({kpi.max_tok_s_at_90_slo:.1f} tok/s)"
        if kpi.max_load_at_90_slo is not None and kpi.max_tok_s_at_90_slo is not None
        else "—"
    )
    slo99_cell = (
        f"`{kpi.max_load_at_99_slo}` ({kpi.max_tok_s_at_99_slo:.1f} tok/s)"
        if kpi.max_load_at_99_slo is not None and kpi.max_tok_s_at_99_slo is not None
        else "—"
    )
    vram_cell = (
        f"{kpi.peak_vram_gib:.2f} GiB ({kpi.peak_vram_pct:.0f}%)"
        if kpi.peak_vram_pct is not None
        else f"{kpi.peak_vram_gib:.2f} GiB"
    )
    return [
        peak_out_cell,
        _fmt_opt(kpi.peak_total_tok_s),
        best_inter_cell,
        peak_gp_cell,
        slo90_cell,
        slo99_cell,
        _fmt_opt(kpi.peak_decode_mbu_pct, "{:.1f}%"),
        vram_cell,
    ]


def render_serving_report_markdown(
    records: Sequence[SchedulerBenchmarkRecord],
    series_list: Sequence[ServingSeries],
    *,
    report_subtitle: str,
    sweep_desc: str,
    load_col_header: str,
    figures: Sequence[tuple[str, str, str]],
    extra_meta_bullets: Sequence[str] = (),
) -> str:
    """渲染统一格式的正式级 Markdown Serving 评测报告。"""
    slo = shared_slo_target(series_list)
    total_vram_mb = extract_total_vram_mb(records)
    kpis_list = [
        compute_serving_kpis(s, total_vram_mb=total_vram_mb) for s in series_list
    ]
    title_prefix = resolve_suite_title_prefix(records)
    suite_name = _extract_single_suite_name(records)
    suite_spec_bullets = (
        (f"- **套件规范**：`{suite_name}`",) if suite_name is not None else ()
    )
    gpu_labels = _format_gpu_labels(records)
    multi_gpu_bullets = (
        (f"- **对比硬件**：{' vs '.join(gpu_labels)}",) if len(gpu_labels) > 1 else ()
    )

    lines: list[str] = [
        f"# {title_prefix} — {report_subtitle}",
        "",
        format_environment_header(records[0]),
        "",
        *suite_spec_bullets,
        f"- **扫描维度**：{sweep_desc}",
        f"- **SLO 约束口径**：{format_slo_spec_text(slo)}",
        *multi_gpu_bullets,
        *extra_meta_bullets,
        "",
        "## 一、核心 Serving KPI 摘要 (Headline Serving KPIs)",
        "",
        "| 配置 / 系列 | Peak Output (tok/s) | Peak Total (tok/s) | Best Interactivity (tok/s/user) | Peak Goodput (tok/s) | Max Load @ ≥90% SLO | Max Load @ ≥99% SLO | Peak Decode MBU | Peak VRAM |",
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    for kpi in kpis_list:
        cells = " | ".join(format_serving_kpi_cells(kpi))
        lines.append(f"| `{kpi.series_label}` | {cells} |")

    section_nums = ("二", "三", "四", "五", "六")
    for idx, (heading, alt_text, filename) in enumerate(figures):
        sec_num = section_nums[idx]
        lines.extend(
            [
                "",
                f"## {sec_num}、{heading}",
                "",
                f"![{alt_text}](./{filename})",
            ]
        )

    op_sec_num = section_nums[len(figures)]
    lines.extend(
        [
            "",
            f"## {op_sec_num}、全扫描点详细测量数据 (Operating Points)",
            "",
        ]
    )

    is_multi = len(series_list) > 1
    header_cols = [
        *(["系列"] if is_multi else []),
        load_col_header,
        "Output (tok/s)",
        "Total (tok/s)",
        "Interactivity (tok/s/u)",
        "TTFT P50/P95/P99 (ms)",
        "TPOT P50/P95/P99 (ms)",
        "ITL P95/P99/Max (ms)",
        "E2E P50/P95/P99 (ms)",
        "SLO Att.",
        "Goodput (tok/s)",
        "Decode MBU",
        "VRAM (GiB)",
    ]
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append(
        "| "
        + " | ".join(
            ":---" if idx == 0 and is_multi else ":-:" for idx in range(len(header_cols))
        )
        + " |"
    )

    def _triple(
        a: float | None, b: float | None, c: float | None, fmt: str = "{:.1f}"
    ) -> str:
        return f"{_fmt_opt(a, fmt)} / {_fmt_opt(b, fmt)} / {_fmt_opt(c, fmt)}"

    for series in series_list:
        for pt in series.points:
            row_cells = [
                *([f"`{series.label}`"] if is_multi else []),
                f"`{pt.load_label}`",
                f"{pt.output_tok_s:.1f}",
                _fmt_opt(pt.total_tok_s),
                _fmt_opt(pt.interactivity_p50),
                _triple(pt.ttft_p50, pt.ttft_p95, pt.ttft_p99),
                _triple(pt.tpot_p50, pt.tpot_p95, pt.tpot_p99),
                _triple(pt.itl_p95, pt.itl_p99, pt.itl_max),
                _triple(pt.e2e_p50, pt.e2e_p95, pt.e2e_p99, "{:.0f}"),
                _fmt_opt(pt.slo_attainment_pct, "{:.1f}%"),
                _fmt_opt(pt.goodput_tok_s),
                _fmt_opt(pt.decode_mbu_pct, "{:.1f}%"),
                f"{pt.peak_allocated_gib:.2f}",
            ]
            lines.append("| " + " | ".join(row_cells) + " |")

    if len(records) == 1 and records[0].comparisons:
        cmp_sec_num = section_nums[len(figures) + 1]
        lines.extend(
            [
                "",
                f"## {cmp_sec_num}、基线相对对比 (Suite Comparisons)",
                "",
                "| Workload | Candidate | Metric | Baseline | Candidate | Change |",
                "| :--- | :--- | :--- | :-: | :-: | :-: |",
            ]
        )
        for comp in records[0].comparisons:
            cand_desc = comp.candidate_key.canonical_id or (
                f"mrr={comp.candidate_key.max_running_requests}"
            )
            lines.append(
                f"| `{comp.candidate_key.workload_id}` | `{cand_desc}` | "
                f"`{comp.metric_name}` | {comp.baseline_value:.2f} | "
                f"{comp.candidate_value:.2f} | {comp.formatted or f'{comp.ratio:.2f}x'} |"
            )

    lines.append("")
    return "\n".join(lines)


__all__ = [
    "PCT_STYLES",
    "PercentileChoice",
    "SERIES_MARKERS",
    "SERIES_PALETTE",
    "ServingHeadlineKpis",
    "ServingPoint",
    "ServingSeries",
    "ServingSuiteDisplay",
    "ServingSweepKind",
    "annotate_pareto_points_multi",
    "annotate_pareto_points_single",
    "build_serving_point",
    "compute_offered_qps",
    "compute_serving_kpis",
    "extract_grouped_series",
    "extract_suite_spec_sections",
    "extract_total_vram_mb",
    "format_serving_kpi_cells",
    "format_serving_subtitle",
    "format_slo_spec_text",
    "import_pyplot",
    "plot_compare_efficiency_and_memory",
    "plot_compare_goodput_and_slo",
    "plot_compare_latency_panel",
    "plot_compare_throughput_and_e2e",
    "plot_single_efficiency_and_memory",
    "plot_single_goodput_and_slo",
    "plot_single_latency_panel",
    "plot_single_throughput_and_e2e",
    "render_serving_report_markdown",
    "resolve_serving_suite_display",
    "resolve_suite_title_prefix",
    "shared_slo_target",
    "simplify_group_labels",
    "strip_mrr_token",
    "style_axis",
    "validate_compare_records_compatibility",
    "validate_scheduler_record",
    "validate_scheduler_records",
]
