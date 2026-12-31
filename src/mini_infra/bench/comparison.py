"""Suite 级跨用例基准指标对比规约（Comparison）与相对统计计算（ComparisonResult）（纯
CPU，无 PyTorch 依赖）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from mini_infra.bench.cases import CaseDimension, CaseDimensionValue, CaseKey
from mini_infra.config import (
    BatchingMethod,
    CudaGraphMode,
    parse_attention_backend_kind,
    parse_batching_policy_kind,
    parse_kv_cache_kind,
)

if TYPE_CHECKING:
    from mini_infra.bench.spec.suite.schema import ComparisonSpec


class MetricKind(str, Enum):
    """指标对比相对统计模式。"""

    SPEEDUP = "speedup"  # baseline / candidate（如耗时/makespan 加速比，数值越小越好）
    GAIN = "gain"  # (candidate - baseline) / baseline（如吞吐量增益，数值越大越好）
    REDUCTION = "reduction"  # (baseline - candidate) / baseline（如显存/token 削减，数值越小越好）


@dataclass(frozen=True)
class ComparisonMetric:
    """指定参与对比的指标点分路径与期望统计模式。"""

    path: str
    kind: MetricKind
    name: str | None = None

    @property
    def _display_name(self) -> str:
        return self.name or self.path.rsplit(".", 1)[-1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "kind": self.kind.value,
            "name": self._display_name,
        }


def _parse_int(
    name: str,
    raw: object,
    *,
    is_nullable: bool = False,
    min_value: int | None = None,
) -> int | None:
    if raw is None and is_nullable:
        return None
    if type(raw) is not int or (min_value is not None and raw < min_value):
        noun = "正整数" if min_value == 1 else "整数"
        suffix = "或 null" if is_nullable else ""
        raise ValueError(f"baseline.{name} 必须是{noun}{suffix}")
    return raw


def _parse_optional_nonempty_str(name: str, raw: object) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"baseline.{name} 必须是非空字符串或 null")
    return raw


@dataclass(frozen=True)
class Comparison:
    """Suite 级泛型对比配置（已解析为强类型，纯 CPU，零 PyTorch 依赖）。"""

    metrics: tuple[ComparisonMetric, ...]
    group_by: tuple[CaseDimension, ...]
    baseline: Mapping[CaseDimension, CaseDimensionValue]

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": [m.to_dict() for m in self.metrics],
            "group_by": [d.value for d in self.group_by],
            "baseline": {
                d.value: None if v is None else str(v) for d, v in self.baseline.items()
            },
        }

    @classmethod
    def from_spec(cls, spec: ComparisonSpec) -> Comparison:
        """从 ComparisonSpec 声明模型装配强类型的运行时 Comparison 对比配置。"""
        baseline: dict[CaseDimension, CaseDimensionValue] = {}
        for dim, raw in spec.baseline.items():
            val: CaseDimensionValue
            match dim:
                case CaseDimension.BATCHING_METHOD:
                    val = BatchingMethod.from_str(str(raw))
                case CaseDimension.CACHING_METHOD:
                    val = parse_kv_cache_kind(str(raw))
                case CaseDimension.WORKLOAD_ID:
                    val = str(raw)
                case CaseDimension.MAX_RUNNING_REQUESTS | CaseDimension.BLOCK_SIZE:
                    val = _parse_int(dim.value, raw)
                case CaseDimension.NUM_BLOCKS | CaseDimension.TOKEN_BUDGET:
                    val = _parse_int(dim.value, raw, is_nullable=True)
                case CaseDimension.NUM_SPECULATIVE_TOKENS:
                    val = _parse_int(dim.value, raw, is_nullable=True, min_value=1)
                case CaseDimension.KV_OFFLOAD_CPU_BLOCKS:
                    val = _parse_int(dim.value, raw, is_nullable=True, min_value=1)
                case CaseDimension.KV_OFFLOAD_SYNC_LOAD_MAX_BLOCKS:
                    val = _parse_int(dim.value, raw, is_nullable=True, min_value=0)
                case CaseDimension.PREFIX_CACHING:
                    if not isinstance(raw, bool):
                        raise ValueError("baseline.prefix_caching 必须是布尔值")
                    val = raw
                case CaseDimension.BATCHING_POLICY:
                    val = parse_batching_policy_kind(str(raw))
                case CaseDimension.ATTENTION_BACKEND:
                    val = parse_attention_backend_kind(str(raw))
                case CaseDimension.CUDAGRAPH_MODE:
                    if not isinstance(raw, str):
                        raise ValueError("baseline.cudagraph_mode 必须是合法模式字符串")
                    val = CudaGraphMode.from_str(raw)
                case CaseDimension.DRAFT_MODEL | CaseDimension.DRAFT_REVISION:
                    val = _parse_optional_nonempty_str(dim.value, raw)
                case _:
                    raise ValueError(f"baseline 不支持维度 {dim.value}")
            baseline[dim] = val
        return cls(
            metrics=tuple(ComparisonMetric(m.path, m.kind, m.name) for m in spec.metrics),
            group_by=tuple(spec.group_by),
            baseline=baseline,
        )


@dataclass(frozen=True)
class ComparisonResult:
    """通用基准指标相对对比结果项。"""

    baseline_key: CaseKey
    candidate_key: CaseKey
    metric_path: str
    metric_name: str
    kind: MetricKind
    baseline_value: float
    candidate_value: float
    ratio: float
    relative_delta: float

    @property
    def _speedup(self) -> float:
        """baseline / candidate（针对越小越好的指标计算加速比，如 makespan）。"""
        return (
            self.baseline_value / self.candidate_value
            if self.candidate_value > 0
            else 1.0
        )

    @property
    def _gain(self) -> float:
        """(candidate - baseline) / baseline（针对越大越好的指标计算相对增益，如吞
        吐量）。"""
        return (
            (self.candidate_value - self.baseline_value) / self.baseline_value
            if self.baseline_value > 0
            else 0.0
        )

    @property
    def _reduction(self) -> float:
        """(baseline - candidate) / baseline（针对越小越好的指标计算相对削减比，如显存
        /Token）。"""
        return (
            (self.baseline_value - self.candidate_value) / self.baseline_value
            if self.baseline_value > 0
            else 0.0
        )

    def _formatted_value(self) -> str:
        if self.kind == MetricKind.SPEEDUP:
            return f"speedup {self._speedup:.2f}x"
        if self.kind == MetricKind.GAIN:
            sign = "+" if self._gain >= 0 else ""
            return f"{self.metric_name} {sign}{self._gain * 100:.1f}%"
        if self.kind == MetricKind.REDUCTION:
            sign = "-" if self._reduction >= 0 else "+"
            return f"{self.metric_name} {sign}{abs(self._reduction) * 100:.1f}%"
        return f"{self.ratio:.4f}"

    def format_summary(self) -> str:
        """格式化单条基准对比摘要行。

        候选侧展示完整参数标签（保留 group_by 分组上下文，避免多组撞行）；若基线携带
        候选侧缺省的参数键（如固定 num_blocks 或非零 sync_max 回退至默认），一并标出
        `vs baseline (...)` 消除单向盲区。
        """
        wid_abbr = self.candidate_key.abbreviated_workload_id
        cand_info = self.candidate_key.abbreviated_engine_config
        cand_tags = self.candidate_key.abbreviated_param_tags
        if cand_tags:
            cand_info = f"{cand_info} ({', '.join(cand_tags)})"
        cand_tag_names = {tag.split("=", 1)[0] for tag in cand_tags}
        base_only_tags = tuple(
            tag
            for tag in self.baseline_key.abbreviated_param_tags
            if tag.split("=", 1)[0] not in cand_tag_names
        )
        base_info = (
            f"baseline ({', '.join(base_only_tags)})" if base_only_tags else "baseline"
        )
        return (
            f"  [{wid_abbr}] {self.metric_name} ({cand_info} vs {base_info}): "
            f"{self._formatted_value()}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_key": self.baseline_key.to_dict(),
            "candidate_key": self.candidate_key.to_dict(),
            "metric_path": self.metric_path,
            "metric_name": self.metric_name,
            "kind": self.kind.value,
            "baseline_value": round(self.baseline_value, 4),
            "candidate_value": round(self.candidate_value, 4),
            "ratio": round(self.ratio, 4),
            "relative_delta": round(self.relative_delta, 4),
            "speedup": round(self._speedup, 4),
            "gain": round(self._gain, 4),
            "reduction": round(self._reduction, 4),
            "formatted": self._formatted_value(),
        }


def _extract_metric_by_path(obj: Any, path: str) -> float:
    """沿点分路径从对象（支持属性读取与 Mapping 键查找）中提取目标标量浮点值。"""
    curr = obj
    for segment in path.split("."):
        if isinstance(curr, Mapping):
            if segment not in curr:
                raise KeyError(
                    f"映射不包含键 '{segment}'（完整路径: '{path}'，可用键: {sorted(curr)}）"
                )
            curr = curr[segment]
        elif hasattr(curr, segment):
            curr = getattr(curr, segment)
        else:
            raise AttributeError(
                f"{type(curr).__name__} 不包含属性 '{segment}'（完整路径: '{path}'）"
            )
    if hasattr(curr, "mean"):
        val = curr.mean
    elif isinstance(curr, (int, float)):
        val = curr
    else:
        raise TypeError(
            f"指标 '{path}' 提取得到不可转换为数值的对象: {curr!r} ({type(curr)})"
        )
    return float(val)


def compute_comparisons(
    case_results: Sequence[Any],
    comparison: Comparison,
) -> list[ComparisonResult]:
    """根据 Comparison 将 case_results 分组，在每组中按 baseline 规则选出基线并计算指标对
    比。"""
    groups: dict[tuple[CaseDimensionValue, ...], list[Any]] = {}
    for r in case_results:
        g_key = r.key.project(comparison.group_by)
        groups.setdefault(g_key, []).append(r)

    comparisons: list[ComparisonResult] = []
    for g_key, group in groups.items():
        matching_baselines = [
            r
            for r in group
            if all(
                r.key.value(dim) == expected
                for dim, expected in comparison.baseline.items()
            )
        ]
        if len(matching_baselines) == 0:
            raise ValueError(
                f"分组 {g_key} 内未找到符合 baseline 约束 {comparison.baseline} 的基线用例。"
                f"组内用例 keys: {[r.key.display_name for r in group]}"
            )
        if len(matching_baselines) > 1:
            raise ValueError(
                f"分组 {g_key} 内找到多个符合 baseline 约束 {comparison.baseline} 的候选用例: "
                f"{[r.key.display_name for r in matching_baselines]}"
            )
        baseline_res = matching_baselines[0]

        for candidate_res in group:
            if candidate_res.key == baseline_res.key:
                continue
            for metric in comparison.metrics:
                b_val = _extract_metric_by_path(baseline_res, metric.path)
                c_val = _extract_metric_by_path(candidate_res, metric.path)
                ratio = c_val / b_val if b_val != 0 else 1.0
                rel_delta = (c_val - b_val) / b_val if b_val != 0 else 0.0

                comparisons.append(
                    ComparisonResult(
                        baseline_key=baseline_res.key,
                        candidate_key=candidate_res.key,
                        metric_path=metric.path,
                        metric_name=metric._display_name,
                        kind=metric.kind,
                        baseline_value=b_val,
                        candidate_value=c_val,
                        ratio=ratio,
                        relative_delta=rel_delta,
                    )
                )
    return comparisons


__all__ = [
    "Comparison",
    "ComparisonMetric",
    "ComparisonResult",
    "MetricKind",
    "compute_comparisons",
]
