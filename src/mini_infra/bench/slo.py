"""SLO Attainment 与 Goodput 强类型定义及多轮统计聚合（纯 CPU，零 PyTorch 依赖）。

- 阶段二 Execution Plane：`SloTarget`（由 `SloSpec` 降级构建的不可变延迟阈值目标）；
- 阶段三 Result Plane：`SloMetrics`（多轮 `ScheduleResult` 达标率与 Goodput 统计分布）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mini_infra.bench.stats import DistributionStats
from mini_infra.core.types import RequestMetrics

if TYPE_CHECKING:
    from mini_infra.bench.spec.common.schema import SloSpec
    from mini_infra.engine.results import ScheduleResult


@dataclass(frozen=True, slots=True)
class SloTarget:
    """不可变请求级服务延迟 SLO 目标阈值（ms，至少声明一项）。"""

    ttft_ms: float | None = None
    tpot_ms: float | None = None
    end_to_end_ms: float | None = None

    def __post_init__(self) -> None:
        if self.ttft_ms is None and self.tpot_ms is None and self.end_to_end_ms is None:
            raise ValueError(
                "SloTarget 至少需要声明 ttft_ms、tpot_ms 或 end_to_end_ms 之一"
            )
        for field_name in ("ttft_ms", "tpot_ms", "end_to_end_ms"):
            val = getattr(self, field_name)
            if val is not None and val <= 0.0:
                raise ValueError(f"SloTarget.{field_name} 必须大于 0，实际为 {val}")

    def is_request_met(self, req: RequestMetrics) -> bool:
        """判定单条请求是否满足全部已声明的 SLO 延迟阈值。

        遵循业界口径：产出 <= 1 个 Token 的请求无 Decode 阶段，不因 `tpot_ms` 判定违约。
        """
        if self.ttft_ms is not None and req.ttft_ms > self.ttft_ms:
            return False
        if (
            self.tpot_ms is not None
            and req.num_output_tokens > 1
            and req.decode_tpot_ms > self.tpot_ms
        ):
            return False
        return not (
            self.end_to_end_ms is not None and req.end_to_end_ms > self.end_to_end_ms
        )

    def to_dict(self) -> dict[str, float]:
        """导出非空 SLO 阈值字典。"""
        data: dict[str, float] = {}
        if self.ttft_ms is not None:
            data["ttft_ms"] = self.ttft_ms
        if self.tpot_ms is not None:
            data["tpot_ms"] = self.tpot_ms
        if self.end_to_end_ms is not None:
            data["end_to_end_ms"] = self.end_to_end_ms
        return data

    @classmethod
    def from_spec(cls, spec: SloSpec) -> SloTarget:
        """从 Spec 层 `SloSpec` 构建不可变执行期 `SloTarget`。"""
        return cls(
            ttft_ms=spec.ttft_ms,
            tpot_ms=spec.tpot_ms,
            end_to_end_ms=spec.end_to_end_ms,
        )


@dataclass(frozen=True)
class SloMetrics:
    """多轮测量下的 SLO Attainment 与 Goodput 统计分布。"""

    target: SloTarget
    attainment_rate: DistributionStats
    goodput_req_s: DistributionStats
    goodput_tok_s: DistributionStats

    def to_dict(self) -> dict[str, Any]:
        """导出为与 `SloMetricsRecord` 对齐的持久化字典结构。"""
        return {
            "target": self.target.to_dict(),
            "attainment_rate": self.attainment_rate.to_dict(),
            "goodput_req_s": self.goodput_req_s.to_dict(),
            "goodput_tok_s": self.goodput_tok_s.to_dict(),
        }

    @classmethod
    def from_runs(
        cls,
        target: SloTarget,
        runs: Sequence[ScheduleResult],
    ) -> SloMetrics:
        """按多轮 `ScheduleResult` 聚合请求级 SLO 达标率与有效吞吐（Goodput）。"""
        if not runs:
            raise ValueError("runs 不能为空")
        attainment_samples: list[float] = []
        goodput_req_samples: list[float] = []
        goodput_tok_samples: list[float] = []

        for run in runs:
            requests = run.request_metrics
            num_total = len(requests)
            met_requests = [r for r in requests if target.is_request_met(r)]
            num_met = len(met_requests)
            attainment_samples.append(num_met / num_total if num_total > 0 else 0.0)

            busy_ms = run.schedule_metrics.busy_ms
            if busy_ms > 0.0:
                goodput_req_samples.append(num_met * 1000.0 / busy_ms)
                met_output_tokens = sum(r.num_output_tokens for r in met_requests)
                goodput_tok_samples.append(met_output_tokens * 1000.0 / busy_ms)
            else:
                goodput_req_samples.append(0.0)
                goodput_tok_samples.append(0.0)

        return cls(
            target=target,
            attainment_rate=DistributionStats.from_samples(attainment_samples),
            goodput_req_s=DistributionStats.from_samples(goodput_req_samples),
            goodput_tok_s=DistributionStats.from_samples(goodput_tok_samples),
        )


__all__ = [
    "SloMetrics",
    "SloTarget",
]
