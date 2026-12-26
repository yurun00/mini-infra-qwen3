"""Benchmark 可视化与图表分析模块对外门面。"""

from mini_infra.bench.plotting.compare import (
    generate_comparison_table,
    plot_mode_comparison,
)
from mini_infra.bench.plotting.history import (
    load_results,
    plot_evolution_and_scaling,
    plot_profiling_and_optimization,
)
from mini_infra.bench.plotting.report import (
    format_environment_header,
    generate_optimization_guidance,
    markdown_table,
)
from mini_infra.bench.plotting.tidy import (
    SCHEDULER_ONLY_PLOT_SPECS,
    SHARED_PLOT_SPECS,
    BenchmarkRecord,
    CaseRecord,
    MetricPlotSpec,
    RecordInput,
    extract_primary_case,
    extract_version_and_tag,
    records_to_wide_df,
    resolve_plot_specs,
    resolve_record_label,
    wide_to_tidy_df,
)

__all__ = [
    "BenchmarkRecord",
    "CaseRecord",
    "MetricPlotSpec",
    "RecordInput",
    "SCHEDULER_ONLY_PLOT_SPECS",
    "SHARED_PLOT_SPECS",
    "extract_primary_case",
    "extract_version_and_tag",
    "format_environment_header",
    "generate_comparison_table",
    "generate_optimization_guidance",
    "load_results",
    "markdown_table",
    "plot_evolution_and_scaling",
    "plot_mode_comparison",
    "plot_profiling_and_optimization",
    "records_to_wide_df",
    "resolve_plot_specs",
    "resolve_record_label",
    "wide_to_tidy_df",
]
