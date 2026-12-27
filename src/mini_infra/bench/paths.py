"""基准评测目录与产物路径常量（零第三方与设备依赖）。

`benchmarks/` 下的 `specs/`、`results/` 与 `reports/` 遵循三树镜像布局：
- `specs/ablation/<engine>/<suite>.yaml`
  -> `results/ablation/<engine>/<suite>/<commit>_<tag>.json`
  -> `reports/ablation/<engine>/<suite>/`
- `specs/release/evolution/<engine>.yaml`
  -> `results/release/<version>/evolution/<engine>.json`
  -> `reports/release/<version>/{SUMMARY.md, evolution/<engine>/, profiling/<engine>/}`
- `specs/release/serving/<suite>.yaml`
  -> `results/release/<version>/serving/<suite>.json`
  -> `reports/release/<version>/{SUMMARY.md, serving/<suite>/}`
"""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

EngineDomain = Literal["lockstep", "scheduler"]

# 项目物理仓库根目录
REPO_ROOT = Path(__file__).resolve().parents[3]

# 评测产物与数据根目录（默认锚定至仓库根目录 benchmarks/，支持环境变量覆盖）
_DEFAULT_BENCH_DIR = REPO_ROOT / "benchmarks"
BENCH_ARTIFACTS_DIR = Path(
    os.environ.get("MINI_INFRA_BENCH_DIR", str(_DEFAULT_BENCH_DIR))
).resolve()

SPECS_DIR = BENCH_ARTIFACTS_DIR / "specs"
RESULTS_DIR = BENCH_ARTIFACTS_DIR / "results"
REPORTS_DIR = BENCH_ARTIFACTS_DIR / "reports"

ABLATION_RESULTS_DIR = RESULTS_DIR / "ablation"
RELEASE_RESULTS_DIR = RESULTS_DIR / "release"
ABLATION_REPORTS_DIR = REPORTS_DIR / "ablation"
RELEASE_REPORTS_DIR = REPORTS_DIR / "release"

CASE_DIR = BENCH_ARTIFACTS_DIR / "case"
GOLDEN_OUTPUT_PATH = BENCH_ARTIFACTS_DIR / "golden" / "golden_output_tokens.json"


def release_evolution_result_path(
    version: str,
    engine: EngineDomain,
    *,
    release_results_dir: Path = RELEASE_RESULTS_DIR,
) -> Path:
    """返回指定发版版本与引擎的标准多规模演进结果 JSON 路径。"""
    return release_results_dir / version / "evolution" / f"{engine}.json"


def release_serving_result_path(
    version: str,
    suite_name: str,
    *,
    release_results_dir: Path = RELEASE_RESULTS_DIR,
) -> Path:
    """返回指定发版版本的 Serving 压力扫描结果 JSON 路径。"""
    return release_results_dir / version / "serving" / f"{suite_name}.json"


def release_report_dir(
    version: str,
    *,
    release_reports_dir: Path = RELEASE_REPORTS_DIR,
) -> Path:
    """返回指定发版版本的自包含报告根目录（`reports/release/<version>/`）。"""
    return release_reports_dir / version


def release_summary_path(
    version: str,
    *,
    release_reports_dir: Path = RELEASE_REPORTS_DIR,
) -> Path:
    """返回指定发版版本的聚合汇总报告路径（`reports/release/<version>/SUMMARY.md`）。"""
    return (
        release_report_dir(version, release_reports_dir=release_reports_dir)
        / "SUMMARY.md"
    )


def release_evolution_figure_path(
    version: str,
    engine: EngineDomain,
    *,
    release_reports_dir: Path = RELEASE_REPORTS_DIR,
) -> Path:
    """返回截至指定版本的跨版本演进趋势图路径（`evolution_and_scaling.png`）。"""
    return (
        release_report_dir(version, release_reports_dir=release_reports_dir)
        / "evolution"
        / engine
        / "evolution_and_scaling.png"
    )


def release_profiling_figure_path(
    version: str,
    engine: EngineDomain,
    *,
    release_reports_dir: Path = RELEASE_REPORTS_DIR,
) -> Path:
    """返回指定发版版本的单点深度剖析图路径（`profiling_and_optimization.png`）。"""
    return (
        release_report_dir(version, release_reports_dir=release_reports_dir)
        / "profiling"
        / engine
        / "profiling_and_optimization.png"
    )


def release_serving_report_dir(
    version: str,
    suite_name: str,
    *,
    release_reports_dir: Path = RELEASE_REPORTS_DIR,
) -> Path:
    """返回指定发版版本的 Serving 报告与图表输出目录。"""
    return release_reports_dir / version / "serving" / suite_name


def release_serving_compare_report_dir(
    suite_name: str,
    releases: Sequence[str],
    *,
    release_reports_dir: Path = RELEASE_REPORTS_DIR,
) -> Path:
    """返回多版本 Serving 叠加对比报告的默认输出目录。"""
    slug = "_vs_".join(releases)
    return release_reports_dir / "comparisons" / f"{suite_name}_{slug}"


def mirror_result_to_report_dir(
    result_path: Path,
    *,
    results_dir: Path = RESULTS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> Path | None:
    """将位于 `results_dir` 下的结果 JSON 路径镜像至对应的 `reports_dir` 输出目录。

    - `results/ablation/<engine>/<suite>/<file>.json`
      -> `reports/ablation/<engine>/<suite>`
    - `results/release/<version>/serving/<suite>.json`
      -> `reports/release/<version>/serving/<suite>`
    - 其他位于 `results_dir` 内的 JSON -> `reports/<rel_without_suffix>`
    - 位于 `results_dir` 之外（如 `tmp/`）返回 `None`。
    """
    resolved = result_path.resolve()
    resolved_results = results_dir.resolve()
    if not resolved.is_relative_to(resolved_results):
        return None
    rel = resolved.relative_to(resolved_results)
    if len(rel.parts) >= 4 and rel.parts[0] == "ablation":
        return reports_dir / rel.parent
    return reports_dir / rel.with_suffix("")


__all__ = [
    "ABLATION_REPORTS_DIR",
    "ABLATION_RESULTS_DIR",
    "BENCH_ARTIFACTS_DIR",
    "CASE_DIR",
    "EngineDomain",
    "GOLDEN_OUTPUT_PATH",
    "RELEASE_REPORTS_DIR",
    "RELEASE_RESULTS_DIR",
    "REPORTS_DIR",
    "REPO_ROOT",
    "RESULTS_DIR",
    "SPECS_DIR",
    "mirror_result_to_report_dir",
    "release_evolution_figure_path",
    "release_evolution_result_path",
    "release_profiling_figure_path",
    "release_report_dir",
    "release_serving_compare_report_dir",
    "release_serving_report_dir",
    "release_serving_result_path",
    "release_summary_path",
]
