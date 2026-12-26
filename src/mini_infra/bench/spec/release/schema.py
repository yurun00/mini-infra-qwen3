"""Release 标准负载的 YAML 声明（`benchmarks/specs/release/<engine>.yaml`）：三档确定性伪
随机负载。

与 suite 不同，release 负载不通过 sweep 扫描，只声明：
    default_seed / system / execution（warmup、repeats）/ scales（每档的 workload 与
    seed_salt）/ checks

每档的随机分布共用 `random.Random(seed * 1000 + seed_salt)`（见 WorkloadSpec），`--seed`
只覆盖 seed。
"""

from typing import Annotated, Any, Literal

from pydantic import Field, TypeAdapter, field_validator, model_validator

from mini_infra.bench.spec.common.schema import (
    BudgetedBatchingPolicySpec,
    CheckSpec,
    ChunkedPrefillSpec,
    ExecutionSpec,
    LockstepEngineSpec,
    MinMaxRunningRequestsCheck,
    PagedCacheSpec,
    RaggedBatchSpec,
    RequestGroupSpec,
    SuiteEngine,
    SystemSpec,
    _Strict,
)
from mini_infra.config import (
    BatchingMethod,
    EngineConfig,
)

ReleaseScale = Literal["small", "medium", "large"]
RELEASE_SCALES: tuple[ReleaseScale, ...] = ("small", "medium", "large")


class ScaleSpec(_Strict):
    seed_salt: Annotated[int, Field(strict=True)]
    workload: dict[str, Any]


class ReleaseSpec(_Strict):
    description: str = ""
    default_seed: Annotated[int, Field(strict=True)]
    system: SystemSpec
    execution: ExecutionSpec = ExecutionSpec()
    scales: dict[ReleaseScale, ScaleSpec]
    checks: list[CheckSpec] = Field(default_factory=list)

    @property
    def engine(self) -> SuiteEngine:
        return self.system.engine_mode.kind

    @property
    def default_engine_config(self) -> EngineConfig:
        """Release YAML 声明的默认 EngineConfig。"""
        return self.system.default_engine_config

    @field_validator("scales")
    @classmethod
    def _all_scales_present(
        cls, value: dict[ReleaseScale, ScaleSpec]
    ) -> dict[ReleaseScale, ScaleSpec]:
        if set(value) != set(RELEASE_SCALES):
            raise ValueError(
                f"scales 必须恰好包含 {list(RELEASE_SCALES)}，实际为 {list(value)}"
            )
        return value

    @model_validator(mode="after")
    def _check_engine(self) -> "ReleaseSpec":
        if self.execution.interleave:
            raise ValueError("release 负载不支持 execution.interleave")
        if isinstance(self.system.engine_mode, LockstepEngineSpec):
            if self.system.speculative_spec is not None:
                raise ValueError("lockstep release 不支持 speculative_spec")
            if isinstance(self.system.caching_spec, PagedCacheSpec):
                raise ValueError("lockstep release 不支持 paged-kv-cache")
            if self.system.cudagraph_mode != "none":
                raise ValueError("lockstep release 不支持 cudagraph_mode")
            if self.system.scheduler_spec.max_running_requests is not None:
                raise ValueError("lockstep release 不支持 max_running_requests")
            policy = self.system.scheduler_spec.batching_policy
            if isinstance(policy, BudgetedBatchingPolicySpec):
                raise ValueError(f"lockstep release 不支持 {policy.kind} 调度策略")
            for check in self.checks:
                if check == "free_batch_slot_at_t0" or isinstance(
                    check, MinMaxRunningRequestsCheck
                ):
                    raise ValueError(f"lockstep release 不支持检查 {check!r}")
        else:
            mrr = self.system.scheduler_spec.max_running_requests
            if mrr is None:
                raise ValueError(
                    "scheduler release 必须在 system.scheduler_spec 中提供 max_running_requests"
                )
            if self.system.cudagraph_mode != "none" and not isinstance(
                self.system.caching_spec, PagedCacheSpec
            ):
                raise ValueError("cudagraph_mode 要求 caching_spec 为 paged-kv-cache")
            policy = self.system.scheduler_spec.batching_policy
            spec = self.system.speculative_spec
            if spec is not None:
                if spec.num_speculative_tokens is None:
                    raise ValueError("speculative_spec 必须提供 num_speculative_tokens")
                if spec.draft_revision is not None and spec.draft_model is None:
                    raise ValueError("指定 draft_revision 时必须同时指定 draft_model")
                if not isinstance(self.system.caching_spec, PagedCacheSpec):
                    raise ValueError(
                        "speculative_spec 要求 caching_spec 为 paged-kv-cache"
                    )
                if self.system.batching_method is not BatchingMethod.CONTINUOUS:
                    raise ValueError(
                        "speculative_spec 要求 batching_method 为 continuous-batching"
                    )
                if not isinstance(policy, RaggedBatchSpec):
                    raise ValueError(
                        "speculative_spec 要求 batching_policy 为 ragged-batch"
                    )
            if isinstance(policy, BudgetedBatchingPolicySpec):
                if self.system.batching_method is not BatchingMethod.CONTINUOUS:
                    raise ValueError(
                        f"{policy.kind} 调度策略要求 batching_method 为 continuous-batching"
                    )
                if policy.token_budget < mrr:
                    raise ValueError(
                        f"token_budget={policy.token_budget} 不能小于 max_running_requests={mrr}"
                    )
                if isinstance(
                    policy, (ChunkedPrefillSpec, RaggedBatchSpec)
                ) and not isinstance(self.system.caching_spec, PagedCacheSpec):
                    raise ValueError(
                        f"{policy.kind} 调度策略要求 caching_spec 为 paged-kv-cache"
                    )
        return self


def release_json_schema() -> dict[str, Any]:
    """导出供 IDE 补全用的 release 声明 JSON Schema（描述 YAML 文件形状）。

    与内部模型的差异：允许 `extends`；`required` 置空（可由 extends 继承）；`scales` 展开
    为 small / medium / large
    三个显式属性；每档 `workload` 含 ${var} 之外的随机分布等，只约束外形（单组字段含义见
    `$defs.RequestGroupSpec`，仅作参考）。
    """
    schema = ReleaseSpec.model_json_schema()
    schema["title"] = "mini-infra release workload"
    schema.pop("required", None)
    schema["properties"]["extends"] = {
        "type": "string",
        "description": "相对当前文件的基底 YAML 路径（映射深合并，列表整体替换）",
    }
    schema["properties"]["scales"] = {
        "type": "object",
        "properties": {scale: {"$ref": "#/$defs/ScaleSpec"} for scale in RELEASE_SCALES},
        "additionalProperties": False,
        "description": "三档标准负载，必须恰好包含 small / medium / large",
    }
    scale_schema = schema["$defs"]["ScaleSpec"]
    scale_schema["properties"]["workload"] = {
        "type": "object",
        "description": "单组简写（count / prompt_len / prompts / output_len / arrival_ms）或 groups；字段含义见 $defs.RequestGroupSpec",
        "properties": {"groups": {"type": "array", "items": {"type": "object"}}},
    }
    group_schema = TypeAdapter(RequestGroupSpec).json_schema()
    schema["$defs"].update(group_schema.pop("$defs", {}))
    schema["$defs"]["RequestGroupSpec"] = group_schema
    return schema


__all__ = [
    "RELEASE_SCALES",
    "ReleaseScale",
    "ReleaseSpec",
    "ScaleSpec",
    "release_json_schema",
]
