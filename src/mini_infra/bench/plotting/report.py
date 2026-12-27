"""跨版本历史演进 Markdown 汇总表与瓶颈诊断报告生成（纯文本报表，零 Matplotlib 依赖）。"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pandas as pd

from mini_infra.bench.plotting.tidy import (
    RecordInput,
    extract_primary_case,
    records_to_wide_df,
    resolve_record_label,
)
from mini_infra.bench.result import (
    DistributionStatsRecord,
    LockstepBenchmarkRecord,
    LockstepCaseRecord,
    SchedulerBenchmarkRecord,
    SchedulerCaseRecord,
    validate_benchmark_record,
)


@dataclass(frozen=True)
class _TableColumnSpec:
    """Markdown 汇总表列规格声明。"""

    header: str
    align: str
    render: Callable[[pd.Series, pd.Series], str]


def format_environment_header(
    target_rec: RecordInput,
    base_rec: RecordInput | None = None,
) -> str:
    """渲染正式实验环境与评测方法学元信息块（支持单 Case 历史记录与多 Case Serving
    套件记录）。"""
    target = validate_benchmark_record(target_rec)
    primary_case = extract_primary_case(target)

    dtype_name = target.model.dtype.removeprefix("torch.")
    model_parts = [f"`{target.model.model}`", f"`{dtype_name}`"]
    if target.model.revision:
        model_parts.append(f"rev `{target.model.revision[:12]}`")
    arch_desc = (
        f"{target.model.num_hidden_layers}L / "
        f"{target.model.num_attention_heads}Q / "
        f"{target.model.num_key_value_heads}KV / d={target.model.head_dim}"
    )
    if target.model_cost and isinstance(target.model_cost.get("n_params"), int | float):
        params_b = float(target.model_cost["n_params"]) / 1e9
        model_parts.append(f"{params_b:.2f}B ({arch_desc})")
    else:
        model_parts.append(arch_desc)

    env = target.env
    hw_parts: list[str] = [str(env.get("gpu", "Unknown GPU"))]
    total_vram_mb = env.get("total_memory_mb")
    if isinstance(total_vram_mb, int | float) and total_vram_mb > 0:
        hw_parts.append(f"VRAM `{total_vram_mb / 1024.0:.1f} GiB`")
    bw = target.peak_specs.get("bandwidth_gbs")
    tflops = target.peak_specs.get("tflops")
    if bw is not None and tflops is not None:
        hw_parts.append(f"Peak `{bw:.0f} GB/s` / `{tflops:.0f} TFLOPS`")
    if env.get("sm_clock_mhz"):
        hw_parts.append(f"SM `{env['sm_clock_mhz']} MHz`")
    if env.get("driver"):
        hw_parts.append(f"Driver `{env['driver']}`")

    sw_parts: list[str] = []
    for key, label in (
        ("torch", "PyTorch"),
        ("cuda", "CUDA"),
        ("triton", "Triton"),
        ("python", "Python"),
    ):
        val = env.get(key)
        if val:
            sw_parts.append(f"{label} `{val}`")

    warmup = target.config.get("warmup", primary_case.warmup)
    repeats = target.config.get("repeats", primary_case.repeats)
    protocol_text = f"`warmup={warmup}`, `repeats={repeats}`, 聚合口径：`median ± std`"

    corr = target.correctness
    if "passed" in corr:
        corr_passed: bool | None = corr.get("passed")
        corr_ratio: float | None = (
            float(corr["match_ratio"])
            if isinstance(corr.get("match_ratio"), int | float)
            else None
        )
    else:
        sub_entries = [v for v in corr.values() if isinstance(v, dict)]
        sub_passes = [v.get("passed") for v in sub_entries if v.get("passed") is not None]
        sub_ratios = [
            float(v["match_ratio"])
            for v in sub_entries
            if isinstance(v.get("match_ratio"), int | float)
        ]
        corr_passed = all(bool(p) for p in sub_passes) if sub_passes else None
        corr_ratio = min(sub_ratios) if sub_ratios else None
    if corr_passed is True:
        ratio_suffix = (
            f" (match `{corr_ratio * 100:.1f}%`)" if corr_ratio is not None else ""
        )
        corr_text = f"✅ Passed{ratio_suffix}（golden 逐 token / 首 token logits 门禁）"
    elif corr_passed is False:
        corr_text = "❌ Failed"
    else:
        corr_text = "—（未启用）"

    commit = str(target.git.get("commit", "n/a"))
    is_dirty = bool(target.git.get("dirty", False))
    git_text = f"`{commit}` ({'dirty working tree' if is_dirty else 'clean'})"
    if base_rec is not None:
        base = validate_benchmark_record(base_rec)
        base_commit = str(base.git.get("commit", "n/a"))
        git_text += f" · Baseline: `{resolve_record_label(base)}` (`{base_commit}`)"

    rows = [
        ("Target Model", " · ".join(model_parts)),
        ("Hardware", " · ".join(hw_parts)),
        ("Software Stack", " · ".join(sw_parts) if sw_parts else "—"),
        ("Protocol", protocol_text),
        ("Correctness Gate", corr_text),
        ("Revision", git_text),
    ]
    lines = [
        "## 实验环境与评测口径 (Experiment Environment & Methodology)",
        "",
        "| 维度 | 配置与实测环境 |",
        "| :--- | :--- |",
        *[f"| **{key}** | {value} |" for key, value in rows],
    ]
    return "\n".join(lines)


def markdown_table(records: Sequence[RecordInput], base: RecordInput) -> str:
    """基于对齐宽表与声明式列规格生成跨版本多规模演进 Markdown 汇总表。"""
    wide_df = records_to_wide_df(records)
    base_df = records_to_wide_df([base])
    default_base_row = base_df.iloc[0]
    base_by_scale = {str(r["scale"]): r for _, r in base_df.iterrows()}

    engines = set(wide_df["engine"].unique())
    has_scheduler_tpot = "decode_tpot_ms_p50.median" in wide_df.columns and bool(
        wide_df["decode_tpot_ms_p50.median"].notna().any()
    )
    has_total_throughput = "total_throughput_tok_s.median" in wide_df.columns and bool(
        wide_df["total_throughput_tok_s.median"].notna().any()
    )
    columns = _resolve_table_columns(
        engines,
        has_scheduler_tpot=has_scheduler_tpot,
        has_total_throughput=has_total_throughput,
    )

    lines = [
        f"基准版本：`{default_base_row['label']}` (`{default_base_row['commit']}`)，"
        f"GPU：{default_base_row['gpu']}，"
        "数值为 median，括号内为相对同 Scale 基准的变化比（>1 表示更快/更高）。",
        "",
        "| " + " | ".join(col.header for col in columns) + " |",
        "| " + " | ".join(col.align for col in columns) + " |",
    ]

    for _, row in wide_df.iterrows():
        scale_name = str(row.get("scale") or "medium")
        base_row = base_by_scale.get(scale_name, default_base_row)
        cells = " | ".join(col.render(row, base_row) for col in columns)
        lines.append(f"| {cells} |")

    return "\n".join(lines)


def generate_optimization_guidance(
    target_rec: RecordInput,
    *,
    profiling_figure_ref: str = "./profiling_and_optimization.png",
    section_heading: str = "## 二、白盒执行剖析与优化指引 (White-Box Execution Anatomy & Next Steps)",
) -> str:
    """根据当前版本代表性 Case 的测量数据提炼白盒瓶颈诊断与下一步演进建议。"""
    validated_target = validate_benchmark_record(target_rec, require_single_case=True)
    header_lines = [
        section_heading,
        "",
        f"![White-Box Execution Anatomy]({profiling_figure_ref})",
        "",
    ]
    if isinstance(validated_target, SchedulerBenchmarkRecord):
        sched_case = extract_primary_case(validated_target)
        body_lines = _format_scheduler_guidance(validated_target, sched_case)
    else:
        lockstep_case = extract_primary_case(validated_target)
        body_lines = _format_lockstep_guidance(validated_target, lockstep_case)
    return "\n".join([*header_lines, *body_lines])


# ============================================================================
# Markdown 汇总表声明式列定义
# ============================================================================


def _col_float(row: pd.Series, col_name: str, default: float = 0.0) -> float:
    val = row.get(col_name)
    if val is None or pd.isna(val):
        return default
    return float(val)


def _format_latency_cell(col_name: str) -> Callable[[pd.Series, pd.Series], str]:
    def _render(row: pd.Series, base_row: pd.Series) -> str:
        curr_val = _col_float(row, col_name)
        base_val = _col_float(base_row, col_name)
        suffix = f" ({base_val / curr_val:.2f}x)" if base_val > 0 and curr_val > 0 else ""
        return f"{curr_val:.2f}{suffix}"

    return _render


def _render_throughput_cell(row: pd.Series, base_row: pd.Series) -> str:
    thr = _col_float(row, "throughput_tok_s.median")
    base_thr = _col_float(base_row, "throughput_tok_s.median")
    suffix = f" ({thr / base_thr:.2f}x)" if base_thr > 0 else ""
    return f"{thr:.1f}{suffix}"


def _render_total_throughput_cell(row: pd.Series, base_row: pd.Series) -> str:
    thr = _col_float(row, "total_throughput_tok_s.median")
    if thr <= 0:
        return "—"
    base_thr = _col_float(base_row, "total_throughput_tok_s.median")
    suffix = f" ({thr / base_thr:.2f}x)" if base_thr > 0 else ""
    return f"{thr:.1f}{suffix}"


def _render_pool_mb_cell(row: pd.Series, _base_row: pd.Series) -> str:
    pool_mb = _col_float(row, "memory.kv_cache.peak_kv_cache_pool_mb")
    return f"{pool_mb:.1f}" if pool_mb > 0 else "—"


def _render_correctness_cell(row: pd.Series, _base_row: pd.Series) -> str:
    passed = row.get("correctness_passed")
    if passed is None or pd.isna(passed):
        return "—"
    return "✅" if bool(passed) else "❌"


def _resolve_table_columns(
    engines: set[str],
    *,
    has_scheduler_tpot: bool = True,
    has_total_throughput: bool = False,
) -> list[_TableColumnSpec]:
    is_pure_lockstep = engines == {"lockstep"}
    is_pure_scheduler = engines == {"scheduler"}

    prefix_cols: list[_TableColumnSpec] = [
        _TableColumnSpec("版本", ":---", lambda r, _b: str(r["label"])),
    ]
    if not (is_pure_lockstep or is_pure_scheduler):
        prefix_cols.append(
            _TableColumnSpec("Engine", ":-:", lambda r, _b: f"`{r['engine']}`")
        )
    prefix_cols.extend(
        [
            _TableColumnSpec(
                "Scale", ":-:", lambda r, _b: f"`{r.get('scale') or 'medium'}`"
            ),
            _TableColumnSpec("commit", ":---", lambda r, _b: str(r["commit"])),
            _TableColumnSpec(
                "total_requests", ":-:", lambda r, _b: str(r["num_total_requests"])
            ),
            _TableColumnSpec("prompt", ":-:", lambda r, _b: str(r["prompt_len_str"])),
            _TableColumnSpec(
                "max_new_tokens", ":-:", lambda r, _b: str(r["max_new_tokens_str"])
            ),
        ]
    )

    if is_pure_lockstep:
        latency_cols = [
            _TableColumnSpec("TTFT (ms)", ":-:", _format_latency_cell("ttft_ms.median")),
            _TableColumnSpec("TPOT (ms)", ":-:", _format_latency_cell("tpot_ms.median")),
        ]
    elif is_pure_scheduler:
        latency_cols = [
            _TableColumnSpec(
                "Makespan (ms)", ":-:", _format_latency_cell("makespan_ms.median")
            ),
            _TableColumnSpec(
                "TTFT P50 (ms)", ":-:", _format_latency_cell("ttft_ms.median")
            ),
        ]
        if has_scheduler_tpot:
            latency_cols.append(
                _TableColumnSpec(
                    "TPOT P50 (ms)",
                    ":-:",
                    lambda r, b: (
                        _format_latency_cell("decode_tpot_ms_p50.median")(r, b)
                        if _col_float(r, "decode_tpot_ms_p50.median") > 0
                        else "—"
                    ),
                )
            )
        latency_cols.append(
            _TableColumnSpec(
                "ITL P95 (ms)",
                ":-:",
                lambda r, _b: f"{_col_float(r, 'itl_ms_p95.median'):.2f}",
            )
        )
    else:
        latency_cols = [
            _TableColumnSpec("TTFT (ms)", ":-:", _format_latency_cell("ttft_ms.median")),
            _TableColumnSpec(
                "TPOT (ms)",
                ":-:",
                lambda r, b: (
                    _format_latency_cell("tpot_ms.median")(r, b)
                    if _col_float(r, "tpot_ms.median") > 0
                    else "—"
                ),
            ),
            _TableColumnSpec(
                "E2E (ms)", ":-:", _format_latency_cell("e2e_wall_ms.median")
            ),
        ]

    tail_cols: list[_TableColumnSpec] = [
        _TableColumnSpec("吞吐 (tok/s)", ":-:", _render_throughput_cell),
    ]
    if has_total_throughput:
        tail_cols.append(
            _TableColumnSpec("总吞吐 (tok/s)", ":-:", _render_total_throughput_cell)
        )
    tail_cols.extend(
        [
            _TableColumnSpec(
                "峰值显存 (MiB)",
                ":-:",
                lambda r, _b: f"{_col_float(r, 'peak_allocated_mb.median'):.0f}",
            ),
            _TableColumnSpec(
                "活跃 KV (MiB)",
                ":-:",
                lambda r, _b: f"{_col_float(r, 'peak_live_kv_cache_mb.median'):.1f}",
            ),
        ]
    )
    if is_pure_scheduler:
        tail_cols.append(
            _TableColumnSpec("KV physical block pool (MiB)", ":-:", _render_pool_mb_cell)
        )
    tail_cols.extend(
        [
            _TableColumnSpec(
                "batch slot 利用率",
                ":-:",
                lambda r, _b: (
                    f"{_col_float(r, 'slot_utilization.median', 1.0) * 100.0:.1f}%"
                ),
            ),
            _TableColumnSpec("正确性", ":-:", _render_correctness_cell),
        ]
    )

    return [*prefix_cols, *latency_cols, *tail_cols]


# ============================================================================
# Scheduler 与 Lockstep 瓶颈诊断与下一步建议组装
# ============================================================================


def _format_scheduler_guidance(
    target_rec: SchedulerBenchmarkRecord,
    sched_case: SchedulerCaseRecord,
) -> list[str]:
    sched = sched_case.schedule
    pack = sched_case.packing
    mem = sched_case.memory

    slot_u = pack.slot_utilization.median if pack else 0.0
    cap_u = (
        pack.running_capacity_utilization.median
        if pack and pack.running_capacity_utilization
        else 0.0
    )
    pad_e = pack.padding_efficiency.median if pack else 0.0
    itl_p50 = sched.itl_ms_p50.median
    itl_p95 = sched.itl_ms_p95.median
    itl_max = sched.itl_ms_max.median
    cache_frac = sched.cache_management_fraction.median
    kv_mb = mem.kv_cache.peak_live_kv_cache_mb

    lines = [
        f"基于当前调度器版本 `{resolve_record_label(target_rec)}`"
        f"（`requests={sched_case.num_total_requests}, "
        f"max_running={sched.max_running_requests}`）下的基准测量与轨迹剖析，诊断如下：\n",
        "### 1. batch slot 与并发容量利用率诊断（调度效率）",
        f"- 🔹 **执行 batch slot 有效率（Slot Utilization）为 {slot_u * 100:.1f}%**，"
        f"**并发容量利用率（Running Capacity Utilization）为 {cap_u * 100:.1f}%**，"
        f"**Prompt Padding 有效率为 {pad_e * 100:.1f}%**。",
    ]
    if pad_e < 0.75:
        lines.append(
            "- 🟡 **变长 Prompt 左填充浪费明显**：建议后续演进引入 "
            "**FlashAttention-Varlen / Ragged Prefill** 消除无效 Padding 计算。"
        )
    eff = sched_case.efficiency
    if eff is not None:
        eff_parts: list[str] = []
        if eff.prefill_mfu is not None:
            eff_parts.append(f"Prefill MFU `{eff.prefill_mfu * 100:.1f}%`")
        if eff.decode_mbu is not None:
            mbu_scope = (
                "（Target 纯模型口径）"
                if sched_case.speculative_metrics is not None
                else ""
            )
            eff_parts.append(f"Decode MBU `{eff.decode_mbu * 100:.1f}%`{mbu_scope}")
        if eff.decode_mfu is not None:
            eff_parts.append(f"Decode MFU `{eff.decode_mfu * 100:.2f}%`")
        if eff_parts:
            lines.append(f"- 🔹 **硬件屋顶线利用率**：{'，'.join(eff_parts)}。")
    lines.append("")

    def _fmt_p99(stat: DistributionStatsRecord | None, fmt: str = ".1f") -> str:
        return f"，P99 = `{stat.median:{fmt}} ms`" if stat is not None else ""

    has_p99 = sched.ttft_ms_p99 is not None
    pf_text = (
        f"**Prefill 延迟**：P50 = `{sched.prefill_ms_p50.median:.1f} ms`，"
        f"P95 = `{sched.prefill_ms_p95.median:.1f} ms`{_fmt_p99(sched.prefill_ms_p99)}；"
        if sched.prefill_ms_p50 is not None and sched.prefill_ms_p95 is not None
        else ""
    )
    tpot_line: list[str] = []
    if sched.decode_tpot_ms_p50 is not None and sched.decode_tpot_ms_p95 is not None:
        tpot_line.append(
            f"- 🔹 **请求级每 Token 解码延迟（TPOT）**："
            f"P50 = `{sched.decode_tpot_ms_p50.median:.2f} ms`，"
            f"P95 = `{sched.decode_tpot_ms_p95.median:.2f} ms`"
            f"{_fmt_p99(sched.decode_tpot_ms_p99, '.2f')}。"
        )
    pct_title = "P50 / P95 / P99" if has_p99 else "P50 vs P95"
    lines.extend(
        [
            f"### 2. 请求排队与尾延迟诊断（{pct_title}）",
            f"- 🔹 **排队延迟**：P50 = `{sched.queue_ms_p50.median:.1f} ms`，"
            f"P95 = `{sched.queue_ms_p95.median:.1f} ms`{_fmt_p99(sched.queue_ms_p99)}；"
            f"{pf_text}**TTFT**：P50 = `{sched.ttft_ms_p50.median:.1f} ms`，"
            f"P95 = `{sched.ttft_ms_p95.median:.1f} ms`{_fmt_p99(sched.ttft_ms_p99)}。",
            *tpot_line,
            f"- 🔹 **相邻 Token 步间延迟（ITL）**：P50 = `{itl_p50:.2f} ms`，"
            f"P95 = `{itl_p95:.2f} ms`{_fmt_p99(sched.itl_ms_p99, '.2f')}，"
            f"Max = `{itl_max:.2f} ms`。",
        ]
    )

    if sched.max_consecutive_prefill_steps is not None:
        num_prefill = sched.num_prefill_steps.median if sched.num_prefill_steps else 0.0
        num_decode = sched.num_decode_steps.median if sched.num_decode_steps else 0.0
        num_mixed = sched.num_mixed_steps.median if sched.num_mixed_steps else 0.0
        mixed_text = f" / Mixed `{num_mixed:.0f}` 步" if num_mixed > 0 else ""
        num_oversize = (
            sched.num_oversize_prefill_steps.median
            if sched.num_oversize_prefill_steps
            else 0.0
        )
        lines.append(
            f"- 🔹 **迭代调度步数**：Prefill `{num_prefill:.0f}` 步 / "
            f"Decode `{num_decode:.0f}` 步{mixed_text}，"
            f"最长连续 Prefill `{sched.max_consecutive_prefill_steps.median:.0f}` 步，"
            f"oversize prefill `{num_oversize:.0f}` 次。"
        )

    if (
        sched.max_prefill_step_tokens is not None
        and sched.max_prefill_step_ms is not None
    ):
        num_chunks = sched.num_prefill_chunks.median if sched.num_prefill_chunks else 0.0
        lines.append(
            f"- 🔹 **Prefill 步规模**：共 `{num_chunks:.0f}` 个 Prompt chunk，"
            f"单步最大 padded token `{sched.max_prefill_step_tokens.median:.0f}`，"
            f"最长 Prefill 步 `{sched.max_prefill_step_ms.median:.2f} ms`（在途 Decode 的阻塞上界）。"
        )

    if sched.num_preemptions is not None and sched.num_preemptions.median > 0:
        recomputed = (
            sched.num_recomputed_tokens.median
            if sched.num_recomputed_tokens is not None
            else 0.0
        )
        lines.append(
            f"- 🔹 **抢占驱逐（recompute）**：共 `{sched.num_preemptions.median:.0f}` 次，"
            f"重算 Token `{recomputed:.0f}` 个。"
        )

    if sched_case.speculative_metrics is not None:
        sm = sched_case.speculative_metrics
        tpot_text = (
            f"TPOT P50 = `{sched.decode_tpot_ms_p50.median:.2f} ms`，"
            if sched.decode_tpot_ms_p50 is not None
            else ""
        )
        total_model_ms = (
            sched_case.e2e_model_ms.median
            if sched_case.e2e_model_ms is not None
            else sched.busy_ms.median
        )
        target_model_ms = max(0.0, total_model_ms - sm.draft_model_ms.median)
        n_draft = sm.num_draft_forward_steps.median
        n_verify = sm.num_target_verify_steps.median
        cost_ratio_note = ""
        if n_draft > 0.0 and n_verify > 0.0 and target_model_ms > 0.0:
            mean_draft_ms = sm.draft_model_ms.median / n_draft
            mean_target_ms = target_model_ms / n_verify
            c_ratio = mean_draft_ms / mean_target_ms
            cost_ratio_note = (
                f"，Draft/Target 单步比 `c={c_ratio:.2f}`"
                f"（Draft `{mean_draft_ms:.1f} ms` / Target `{mean_target_ms:.1f} ms`）"
            )
        prep_note = (
            f"，Draft Prep `{sm.draft_prepare_ms.median:.1f} ms`"
            if sm.draft_prepare_ms.median > 0.0
            else ""
        )
        lines.append(
            f"- 🔹 **Speculative Decoding（k={sm.num_speculative_tokens}）**："
            f"{tpot_text}草稿接受率 `{sm.acceptance_rate.median * 100:.1f}%`，"
            f"平均单轮有效产出 `{sm.mean_acceptance_length.median:.2f}` Token，"
            f"Draft 前向耗时 `{sm.draft_model_ms.median:.2f} ms`"
            f"（Draft `{n_draft:.0f}` 步 / Target 验证 `{n_verify:.0f}` 步）"
            f"{cost_ratio_note}{prep_note}。"
        )

    paged = mem.kv_cache.paged_cache
    if (
        sched_case.paged_cache_config is not None
        and sched_case.paged_cache_config.prefix_caching
        and paged is not None
        and paged.prefix_cache_prompt_tokens > 0
    ):
        hit_rate_pct = (
            100.0 * paged.prefix_cache_hit_tokens / paged.prefix_cache_prompt_tokens
        )
        total_allocs = paged.block_cold_allocation_count + paged.block_reuse_count
        reuse_pct = (
            100.0 * paged.block_reuse_count / total_allocs if total_allocs > 0 else 0.0
        )
        zero_note = (
            "（独立 Prompt 负载无共享前缀）" if paged.prefix_cache_hit_tokens == 0 else ""
        )
        lines.append(
            f"- 🔹 **Prefix Caching**：Token 命中率 `{hit_rate_pct:.1f}%`"
            f"（`{paged.prefix_cache_hit_tokens}/{paged.prefix_cache_prompt_tokens}`）"
            f"{zero_note}，physical block 复用率 `{reuse_pct:.1f}%`，"
            f"惰性淘汰 `{paged.prefix_cache_block_eviction_count}` 个 cached block。"
        )

    cg = sched_case.cudagraph_capture_profile
    if cg is not None:
        mib = float(1024**2)
        ws_bytes = cg.piecewise.workspace_bytes if cg.piecewise is not None else 0
        cg_mem_mb = (cg.static_buffer_bytes + cg.capture_allocated_bytes + ws_bytes) / mib
        bucket_parts: list[str] = []
        if cg.captured_batch_sizes:
            bucket_parts.append(f"Full Decode `{len(cg.captured_batch_sizes)}` 桶")
        if cg.piecewise is not None:
            bucket_parts.append(
                f"Piecewise `{len(cg.piecewise.captured_token_sizes)}` 桶 × "
                f"`{cg.piecewise.num_segments}` 段"
            )
        hs_parts: list[str] = []
        if sched.mean_decode_host_submit_ms is not None:
            hs_parts.append(
                f"Decode Host Submit `{sched.mean_decode_host_submit_ms.median:.2f} ms`"
            )
        if (
            sched.mean_mixed_host_submit_ms is not None
            and sched.mean_mixed_step_ms is not None
            and sched.mean_mixed_step_ms.median > 0
        ):
            hs_parts.append(
                f"Mixed Host Submit `{sched.mean_mixed_host_submit_ms.median:.2f} ms`"
            )
        hs_suffix = f"，{' / '.join(hs_parts)}" if hs_parts else ""
        disp_suffix = ""
        if (
            sched.num_full_cudagraph_steps is not None
            and sched.num_piecewise_cudagraph_steps is not None
            and sched.num_eager_steps is not None
        ):
            n_full = sched.num_full_cudagraph_steps.median
            n_pw = sched.num_piecewise_cudagraph_steps.median
            n_eager = sched.num_eager_steps.median
            total_disp = n_full + n_pw + n_eager
            if total_disp > 0.0:
                disp_suffix = (
                    f"，步级分派：Full `{n_full:.0f}` ({100.0 * n_full / total_disp:.0f}%) / "
                    f"Piecewise `{n_pw:.0f}` ({100.0 * n_pw / total_disp:.0f}%) / "
                    f"Eager `{n_eager:.0f}` ({100.0 * n_eager / total_disp:.0f}%)"
                )
        lines.append(
            f"- 🔹 **CUDA Graph（`{cg.cudagraph_mode}`）**：录制耗时 `{cg.capture_ms:.1f} ms`，"
            f"{' + '.join(bucket_parts) or '未录制桶'}，"
            f"静态缓冲与工作区 `{cg_mem_mb:.1f} MiB`{hs_suffix}{disp_suffix}。"
        )

    if itl_p50 > 0 and itl_max > itl_p50 * 1.4:
        lines.append(
            "- 🟡 **观测到新请求 Prefill 插队导致的 Decode 尾延迟毛刺（ITL Max > 1.4x P50）**："
            f"建议引入 {_resolve_itl_spike_advice(sched_case.engine_config)}"
        )
    lines.append("")

    block_fill_note = (
        f"，physical block 内部槽位利用率（Block Fill）为 "
        f"**{paged.mean_block_utilization * 100:.1f}%**"
        if paged is not None and paged.mean_block_utilization is not None
        else ""
    )
    moved_bytes = mem.kv_cache.cache_realign_moved_bytes
    realign_note = (
        f"，Dense 扩容/重排累计搬移 **{moved_bytes / (1024**2):.1f} MiB**"
        if moved_bytes > 0
        else ""
    )
    lines.extend(
        [
            "### 3. 显存足迹与 KV Cache 管理诊断",
            f"- 🔹 **峰值活跃 KV Cache 为 {kv_mb:.1f} MiB**，"
            f"动态显存峰值增量为 **{mem.dynamic_peak_mb:.1f} MiB**，"
            f"Allocator 预留碎片为 **{mem.fragmentation_mb:.1f} MiB**，"
            f"Cache 搬移开销占比为 **{cache_frac * 100:.2f}%**"
            f"{realign_note}{block_fill_note}。",
            f"- 👉 **下一步核心演进方向**：{_resolve_scheduler_roadmap(target_rec, sched_case)}",
            "",
        ]
    )
    return lines


def _resolve_itl_spike_advice(engine_config: str) -> str:
    if "ragged-batch" in engine_config and "piecewise" in engine_config:
        return (
            "**更小的 token_budget** 以缩短单步混批（MIXED）计算量，或引入 "
            "**异步调度流水线** 与 **算子融合** 进一步压低步间延迟。"
        )
    if "ragged-batch" in engine_config and "cuda-graph" in engine_config:
        return (
            "**更小的 token_budget** 以缩短单步混批（MIXED）耗时，或开启 "
            "**Piecewise CUDA Graph**（`--cudagraph-mode full-and-piecewise`）"
            "捕获混批步的非 Attention 算子。"
        )
    if "ragged-batch" in engine_config:
        return (
            "**更小的 token_budget** 以缩短单步混批（MIXED）耗时，并结合 **CUDA Graph** "
            "压低纯 Decode 步发射底噪。"
        )
    if "chunked-prefill" in engine_config:
        return (
            "**Ragged Batch 统一混批策略**（`--batching-policy ragged-batch`，解除 P/D 相位互斥，"
            "在单步内与在途 Decode 混批执行），或调小 `token_budget`。"
        )
    if "token-budget" in engine_config:
        return (
            "**Chunked Prefill 组批策略**（`--batching-policy chunked-prefill`，需 paged-kv-cache），"
            "将长 Prompt 切成 chunk 与 Decode 交织执行（软预算下 oversize prefill 仍会整段阻塞）。"
        )
    return (
        "**token-budget 组批策略**（`--batching-policy token-budget`）限制单次 Prefill 规模并启用 "
        "decode protection，再演进到 **Chunked Prefill**（`--batching-policy chunked-prefill`）。"
    )


def _resolve_scheduler_roadmap(
    target_rec: SchedulerBenchmarkRecord,
    sched_case: SchedulerCaseRecord,
) -> str:
    engine_cfg_lower = sched_case.engine_config.lower()
    feature_lower = (target_rec.release_feature or "").lower()

    has_speculative = (
        "speculative(" in engine_cfg_lower
        or "speculative" in feature_lower
        or sched_case.speculative_metrics is not None
    )
    has_piecewise_cuda_graph = (
        "piecewise" in engine_cfg_lower
        or "piecewise" in feature_lower
        or (
            sched_case.cudagraph_capture_profile is not None
            and (
                sched_case.cudagraph_capture_profile.piecewise is not None
                or "piecewise"
                in str(sched_case.cudagraph_capture_profile.cudagraph_mode).lower()
            )
        )
    )
    has_cuda_graph = (
        "cuda-graph" in engine_cfg_lower
        or "cuda graph" in feature_lower
        or sched_case.cudagraph_capture_profile is not None
    )
    has_ragged_batch = "ragged-batch" in engine_cfg_lower or "ragged" in feature_lower
    has_varlen_attention = "varlen" in feature_lower
    has_flash_attention = "flash-attention" in engine_cfg_lower
    has_prefix_caching = "prefix_caching" in engine_cfg_lower or bool(
        sched_case.paged_cache_config and sched_case.paged_cache_config.prefix_caching
    )
    is_paged = "paged" in engine_cfg_lower or "paged" in feature_lower

    if has_speculative:
        return (
            "引入 **CUDA Graph（捕获 Draft 单步提议与 Target 分桶验证步以压低每轮 Launch 墙）**、"
            "**异步调度流水线（消除每步验证后的 D2H 同步）** 与 "
            "**轻量级 Draft Head（如 EAGLE / Medusa）或动态调整 Draft Length**，进一步降低验证轮开销并提升有效加速比。"
        )
    if has_piecewise_cuda_graph:
        return (
            "引入 **异步调度流水线（GPU 侧采样与多步重叠以消除每步 D2H 同步）**、"
            "**Speculative Decoding（多 Token 并行验证）** 与 "
            "**Tensor Parallelism / 算子融合**，进一步突破单卡延迟与吞吐上限。"
        )
    if has_cuda_graph:
        return (
            "引入 **Piecewise CUDA Graph（分段捕获 Prefill / MIXED 步非 Attention 算子）**、"
            "**异步调度流水线（GPU 侧采样与多步重叠以消除每步 D2H 同步）** 与 "
            "**Tensor Parallelism / 算子融合**，进一步压低混批步发射底噪并扩展单卡吞吐上限。"
        )
    if has_ragged_batch:
        return (
            "引入 **CUDA Graph（捕获 Decode 与分桶 MIXED 步以消除主机侧 Kernel Launch 墙）**、"
            "**Split-KV Scratchpad 复用** 与 **Preemption / Watermark 容量治理**，"
            "将单步发射底噪压低后进一步释放 Ragged Batch 的端到端吞吐与流式延迟上限。"
        )
    if has_varlen_attention:
        return (
            "引入 **CUDA Graph（捕获 Decode 步以消除主机侧 Kernel Launch 墙）**、"
            "**P+D 混批（Unified Token-Budget 调度）** 与 **Split-KV Scratchpad 复用**，"
            "进一步压缩小模型 Decode 步底噪并释放 Paged Varlen 引擎的端到端吞吐上限。"
        )
    if has_flash_attention:
        return (
            "引入 **FlashAttention-Varlen（变长无 Padding 前向与 P/D 混批）** 与 "
            "**融合 Paged / Split-KV Attention Kernel**，"
            "按 block table 直接寻址 physical block pool，消除变长 Padding 计算与 Paged Decode 跨层 gather 拷贝开销。"
        )
    if has_prefix_caching:
        return (
            "引入 **FlashAttention / SDPA 算子融合** 与 **融合 Paged Attention Kernel**，"
            "消除 Prefill 阶段的二次方 Attention 显存占用与跨层 gather 拷贝开销。"
        )
    if is_paged:
        return (
            "引入 **Prefix Cache（前缀缓存与物理块复用）** 与 **融合 Paged Attention Kernel**，"
            "按物理 Block 按需复用长 Prompt 并消除 Prefill 阶段的高峰值激活与跨层 gather 拷贝开销。"
        )
    return (
        "引入 **Paged KV Cache（分页键值缓存）** 与 **Prefix Cache**，"
        "按固定大小物理 Block 按需分配与复用，彻底消除按最长序列预分配的显存碎片与稠密 batch slot 搬移。"
    )


def _format_lockstep_guidance(
    target_rec: LockstepBenchmarkRecord,
    lockstep_case: LockstepCaseRecord,
) -> list[str]:
    breakdown = lockstep_case.op_latency_breakdown
    if not (isinstance(breakdown, dict) and breakdown.get("time_share_by_module")):
        return [
            f"> 提示：当前版本 `{resolve_record_label(target_rec)}` 中未包含详细的算子剖析采样数据。"
            "使用 `mini-infra bench lockstep case --profiling-mode dedicated-pass` 重跑可获取完整算子诊断。"
        ]

    by_mod = breakdown.get("time_share_by_module", {})
    by_cat = breakdown.get("time_share_by_kernel_category", {})
    eff = lockstep_case.efficiency
    mem = lockstep_case.memory
    busy = (
        lockstep_case.gpu_time_ratio.median
        if lockstep_case.gpu_time_ratio is not None
        else 1.0
    )

    lines = [
        f"基于当前版本 `{resolve_record_label(target_rec)}`"
        f"（`prompt={lockstep_case.prompt_len}`）下的基准测量与 profiling 结果，诊断如下：\n",
        "### 1. 架构模块瓶颈诊断（改哪里？）",
    ]

    attn_share = float(by_mod.get("attention_block", 0.0))
    norm_share = float(by_mod.get("norm", 0.0))
    mlp_share = float(by_mod.get("mlp_block", 0.0))
    if attn_share >= 0.25:
        lines.append(
            f"- 🔴 **Attention 模块耗时占比最高（{attn_share * 100:.1f}%）**：\n"
            "  - 👉 **优先优化行动**：引入 KV Cache / FlashAttention 算子融合。"
        )
    if norm_share > 0.08:
        lines.append(
            f"- 🟡 **RMSNorm 调用开销显著（耗时占比 {norm_share * 100:.1f}%）**：建议实施 Fused RMSNorm。"
        )
    if mlp_share > 0.15:
        lines.append(
            f"- 🟡 **MLP Block 占比偏高（耗时占比 {mlp_share * 100:.1f}%）**：建议针对 Gate/Up 实施 SwiGLU 融合。"
        )
    if not (attn_share >= 0.25 or norm_share > 0.08 or mlp_share > 0.15):
        top_mod = max(by_mod.items(), key=lambda kv: kv[1])[0] if by_mod else "unknown"
        lines.append(
            f"- 🔹 当前耗时最高的架构模块为 `{top_mod}`"
            f"（占比 {float(by_mod.get(top_mod, 0.0)) * 100:.1f}%）。"
        )
    lines.append("")

    gemm_share = float(by_cat.get("gemm", 0.0))
    elem_mem_share = float(by_cat.get("elementwise", 0.0)) + float(
        by_cat.get("memory", 0.0)
    )
    lines.extend(
        [
            "### 2. 算子类型与访存诊断（怎么改？）",
            f"- 🔹 **GEMM 矩阵乘占 {gemm_share * 100:.1f}%**，"
            f"**Elementwise + Memory 搬运占 {elem_mem_share * 100:.1f}%**。",
            "",
            "### 3. 硬件物理天花板差距",
        ]
    )
    if eff is not None and eff.decode_mbu is not None:
        lines.append(
            f"- 🔹 **Decode MBU（显存带宽利用率）为 {eff.decode_mbu * 100:.1f}%**。"
        )
    if busy < 0.90:
        lines.append(
            f"- 🔹 **GPU 忙碌比例为 {busy * 100:.1f}%**：建议引入 CUDA Graph 消除 CPU 发射开销。"
        )
    else:
        lines.append(
            f"- 🔹 **GPU 忙碌比例达到 {busy * 100:.1f}%**：瓶颈主要在 GPU 端计算与访存。"
        )
    lines.extend(
        [
            "",
            "### 4. 显存足迹与碎片诊断",
            f"- 🔹 纯动态增量为 **{mem.dynamic_peak_mb:.1f} MiB**，"
            f"Allocator 碎片与预留为 **{mem.fragmentation_mb:.1f} MiB**。",
            "",
        ]
    )

    top_kernels = breakdown.get("top_kernels", [])
    if top_kernels:
        lines.extend(
            [
                "### 5. 当前 Top 8 热点 Kernel 明细",
                "| 序号 | Kernel 名称 | 类别 | CUDA 耗时 (ms) | 耗时占比 | 调用次数 |",
                "| :-: | :--- | :-: | :-: | :-: | :-: |",
            ]
        )
        for rank_number, kernel in enumerate(top_kernels[:8], 1):
            k_name = str(kernel["name"])[:40]
            lines.append(
                f"| {rank_number} | `{k_name}` | {kernel['category']} | "
                f"{float(kernel['cuda_ms']):.2f} | {float(kernel['share']) * 100:.1f}% | "
                f"{kernel['calls']} |"
            )
        lines.append("")

    return lines


__all__ = [
    "format_environment_header",
    "generate_optimization_guidance",
    "markdown_table",
]
