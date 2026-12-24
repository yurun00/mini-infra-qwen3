"""齐步（Lockstep）基准测试终端展示与表格格式化（format.py）。"""

from collections.abc import Sequence

from mini_infra.bench.cases import BenchmarkCase, SyntheticPrompts
from mini_infra.bench.format import format_lengths
from mini_infra.bench.lockstep.results import LockstepCaseResult


def _format_case_row(w: LockstepCaseResult, has_packing: bool) -> list[str]:
    """渲染单个用例的一行 CSV 字段（列顺序与 format_table 表头一致）。"""
    assert isinstance(w.workload_profile.prompt_source, SyntheticPrompts)
    ttft = w.lockstep_metrics.ttft_ms
    tpot = w.lockstep_metrics.mean_tpot_ms
    row = [
        str(w.key.engine_config),
        format_lengths(w.workload_profile.prompt_source.prompt_lens),
        format_lengths(w.workload_profile.output_budgets),
        f"{ttft.mean:.3f}",
        f"{tpot.mean:.3f}",
        f"{tpot.median:.3f}",
        f"{tpot.p95:.3f}",
        f"{w.metrics.e2e_wall_ms.mean:.3f}",
        f"{w.metrics.e2e_model_ms.mean:.3f}",
        f"{(w.memory.prefill_mb or 0.0):.2f}",
        f"{w.memory.peak_allocated_mb:.2f}",
        f"{w.memory.kv_cache.peak_live_kv_cache_mb:.2f}",
    ]
    pack = w.packing
    if has_packing:
        if pack:
            row.extend(
                [
                    f"{pack.padding_efficiency.mean * 100:.2f}%",
                    f"{pack.slot_utilization.mean * 100:.2f}%",
                    f"{w.metrics.effective_prompt_tok_s.mean:.1f}",
                ]
            )
        else:
            row.extend(["", "", ""])
    return row


def format_table(case_results: Sequence[LockstepCaseResult]) -> str:
    """将用例结果列表格式化为标准 CSV 文本。"""
    header = [
        "engine_config",
        "prompt_tokens",
        "generated_tokens",
        "prefill_ms_mean",
        "decode_ms_mean",
        "decode_ms_p50",
        "decode_ms_p95",
        "end_to_end_wall_ms_mean",
        "end_to_end_model_ms_mean",
        "memory_after_prefill_mib_max",
        "peak_memory_mib_max",
        "peak_live_kv_cache_mb",
    ]

    has_packing = any(w.packing is not None for w in case_results)
    if has_packing:
        header.extend(
            ["padding_efficiency", "slot_utilization", "effective_prompt_tok_s"]
        )

    lines = [",".join(header)]
    for w in case_results:
        lines.append(",".join(_format_case_row(w, has_packing)))
    return "\n".join(lines)


def format_suite_plan(
    suite_name: str, cases: "Sequence[BenchmarkCase]", warmup: int, repeats: int
) -> str:
    """格式化 Lockstep 套件的用例列表，用于 --dry-run 预览（用例顺序即执行顺序）。"""
    lines = [
        f"Lockstep 基准评测执行计划（suite={suite_name}，共 {len(cases)} 个用例，"
        f"每个 warmup={warmup} repeats={repeats}）："
    ]
    for i, case in enumerate(cases, 1):
        assert isinstance(case.workload_profile.prompt_source, SyntheticPrompts)
        lines.append(
            f"  [{i:02d}] mode={case.engine_config} batch={case.workload_profile.num_total_requests} "
            f"prompt={format_lengths(case.workload_profile.prompt_source.prompt_lens)} "
            f"max_new_tokens={format_lengths(case.workload_profile.output_budgets)}"
        )
    return "\n".join(lines)


__all__ = [
    "format_suite_plan",
    "format_table",
]
