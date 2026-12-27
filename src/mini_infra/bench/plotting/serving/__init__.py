"""Serving 性能可视化与正式报告生成子包（按 Concurrency / QPS 与单/多系列显式分工）。"""

from mini_infra.bench.plotting.serving._common import (
    PercentileChoice,
    ServingHeadlineKpis,
    ServingPoint,
    ServingSeries,
    compute_serving_kpis,
)
from mini_infra.bench.plotting.serving.concurrency import (
    extract_compare_concurrency_series,
    extract_concurrency_series,
    generate_compare_concurrency_report,
    generate_concurrency_report,
    plot_compare_concurrency_pareto,
    plot_compare_concurrency_scaling_and_slo,
    plot_concurrency_pareto,
    plot_concurrency_scaling_and_slo,
)
from mini_infra.bench.plotting.serving.qps import (
    extract_compare_qps_series,
    extract_qps_series,
    generate_compare_qps_report,
    generate_qps_report,
    plot_compare_qps_interactivity_and_efficiency,
    plot_compare_qps_load_sweep_and_slo,
    plot_qps_interactivity_and_efficiency,
    plot_qps_load_sweep_and_slo,
)

__all__ = [
    "PercentileChoice",
    "ServingHeadlineKpis",
    "ServingPoint",
    "ServingSeries",
    "compute_serving_kpis",
    "extract_compare_concurrency_series",
    "extract_compare_qps_series",
    "extract_concurrency_series",
    "extract_qps_series",
    "generate_compare_concurrency_report",
    "generate_compare_qps_report",
    "generate_concurrency_report",
    "generate_qps_report",
    "plot_compare_concurrency_pareto",
    "plot_compare_concurrency_scaling_and_slo",
    "plot_compare_qps_interactivity_and_efficiency",
    "plot_compare_qps_load_sweep_and_slo",
    "plot_concurrency_pareto",
    "plot_concurrency_scaling_and_slo",
    "plot_qps_interactivity_and_efficiency",
    "plot_qps_load_sweep_and_slo",
]
