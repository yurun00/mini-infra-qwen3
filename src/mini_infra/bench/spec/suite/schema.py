"""Suite YAML 声明式配置 schema（Pydantic v2，纯 CPU）。

YAML 是外部输入边界：这里一次性完成全部校验，下游（expand / suites / run_suite）只信任已校
验的类型。

结构（与 docs 中的 YAML 设计一一对应）::

    name / engine / description
    execution:  warmup / repeats / interleave
    system:     engine_mode / batching_method / caching_spec / scheduler_spec
    workload:   vars / id / (groups | 单组简写字段)
    sweep:      workload（dict-of-lists 笛卡尔积，或 list-of-dicts 显式场景）/ system
    comparison: metrics / group_by / baseline
    checks:     具名语义守卫

完整 EBNF 形式化语法与字段语义规范见 `docs/benchmarks/spec-schema.md`。
"""

import re
from typing import Annotated, Any

from pydantic import Field, TypeAdapter, field_validator, model_validator

from mini_infra.bench.cases import CaseDimension
from mini_infra.bench.comparison import MetricKind
from mini_infra.bench.spec.common.schema import (
    BudgetedBatchingPolicySpec,
    CachingSpec,
    CheckSpec,
    ChunkedPrefillSpec,
    ExecutionSpec,
    MinMaxRunningRequestsCheck,
    PagedCacheSpec,
    RaggedBatchSpec,
    RequestGroupSpec,
    SchedulerEngineSpec,
    SchedulerSpec,
    SpeculativeSpec,
    SuiteEngine,
    SystemSpec,
    _Strict,
)
from mini_infra.engine import BatchingMethod
from mini_infra.model.attention import AttentionBackendKind
from mini_infra.worker.cudagraph_dispatcher import CudaGraphMode

_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")


# --------------------------------------------------------------------------- 负载模板


class WorkloadTemplate(_Strict):
    """含 ${var} 占位符的负载模板；每个 sweep 点插值后才构成具体 WorkloadSpec。"""

    vars: dict[str, Any] = Field(default_factory=dict)
    id: Annotated[str, Field(min_length=1)]
    body: dict[str, Any]


# --------------------------------------------------------------------------- 扫描


class SystemSweepSpec(_Strict):
    """系统层扫描轴：仅显式指定的字段会在 expand 阶段展开为多个候选点。"""

    batching_method: Annotated[list[BatchingMethod], Field(min_length=1)] | None = None
    caching_spec: Annotated[list[CachingSpec], Field(min_length=1)] | None = None
    scheduler_spec: Annotated[list[SchedulerSpec], Field(min_length=1)] | None = None
    attention_backend: (
        Annotated[list[AttentionBackendKind], Field(min_length=1)] | None
    ) = None
    cudagraph_mode: Annotated[list[CudaGraphMode], Field(min_length=1)] | None = None
    speculative_spec: (
        Annotated[list[SpeculativeSpec | None], Field(min_length=1)] | None
    ) = None


class SweepSpec(_Strict):
    """dict-of-lists = 笛卡尔积；list-of-dicts（仅 workload）= 显式场景列表。"""

    workload: dict[str, list[Any]] | list[dict[str, Any]] = Field(default_factory=dict)
    system: SystemSweepSpec = Field(default_factory=SystemSweepSpec)

    @field_validator("workload")
    @classmethod
    def _non_empty_axes(cls, value: dict[str, list[Any]] | list[dict[str, Any]]) -> Any:
        if isinstance(value, dict):
            for key, values in value.items():
                if not values:
                    raise ValueError(f"sweep.workload.{key} 不能为空列表")
        elif any(not scenario for scenario in value):
            raise ValueError("sweep.workload 的每个场景必须至少覆盖一个变量")
        return value


# --------------------------------------------------------------------------- 对比与守卫


class MetricSpec(_Strict):
    path: Annotated[str, Field(min_length=1)]
    kind: MetricKind
    name: str | None = None


class ComparisonSpec(_Strict):
    metrics: Annotated[list[MetricSpec], Field(min_length=1)]
    group_by: Annotated[list[CaseDimension], Field(min_length=1)]
    baseline: Annotated[dict[CaseDimension, bool | str | int | None], Field(min_length=1)]


# --------------------------------------------------------------------------- 顶层


class SuiteSpec(_Strict):
    """一份完整的 suite 声明。"""

    name: str
    description: str = ""
    execution: ExecutionSpec = ExecutionSpec()
    system: SystemSpec
    workload: WorkloadTemplate
    sweep: SweepSpec = SweepSpec()
    comparison: ComparisonSpec | None = None
    checks: list[CheckSpec] = Field(default_factory=list)

    @property
    def engine(self) -> SuiteEngine:
        return self.system.engine_mode.kind

    @property
    def effective_sweep_batching_methods(self) -> list[BatchingMethod]:
        """计算 sweep 展开实际生效的 BatchingMethod 列表：未配置 sweep 时取
        system.batching_method。"""
        if self.sweep.system.batching_method is None:
            return [self.system.batching_method]
        return list(self.sweep.system.batching_method)

    @property
    def effective_sweep_caching_specs(self) -> list[CachingSpec]:
        """计算 sweep 展开实际生效的 CachingSpec 列表：同类变体未显式指定的字段从
        system.caching_spec 继承。"""
        if self.sweep.system.caching_spec is None:
            return [self.system.caching_spec]
        return [
            s.inherit_from(self.system.caching_spec)
            for s in self.sweep.system.caching_spec
        ]

    @property
    def effective_sweep_scheduler_specs(self) -> list[SchedulerSpec]:
        """计算 sweep 展开实际生效的 SchedulerSpec 列表：sweep 项未显式指定的字段从
        system.scheduler_spec 继承。"""
        if self.sweep.system.scheduler_spec is None:
            return [self.system.scheduler_spec]
        return [
            s.inherit_from(self.system.scheduler_spec)
            for s in self.sweep.system.scheduler_spec
        ]

    @property
    def effective_sweep_attention_backends(self) -> list[AttentionBackendKind]:
        """计算 sweep 展开实际生效的 AttentionBackendKind 列表：未配置 sweep 时取
        system.attention_backend。"""
        if self.sweep.system.attention_backend is None:
            return [self.system.attention_backend]
        return list(self.sweep.system.attention_backend)

    @property
    def effective_sweep_cudagraph_modes(self) -> list[CudaGraphMode]:
        """计算 sweep 展开实际生效的 CudaGraphMode 列表：未配置 sweep 时取
        system.cudagraph_mode。"""
        if self.sweep.system.cudagraph_mode is None:
            return [self.system.cudagraph_mode]
        return list(self.sweep.system.cudagraph_mode)

    @property
    def effective_sweep_speculative_specs(self) -> list[SpeculativeSpec | None]:
        """计算 sweep 展开实际生效的 SpeculativeSpec 列表：非空项未显式指定的字段从
        system.speculative_spec 继承。"""
        if self.sweep.system.speculative_spec is None:
            return [self.system.speculative_spec]
        base = self.system.speculative_spec
        return [
            None if s is None else s.inherit_from(base)
            for s in self.sweep.system.speculative_spec
        ]

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        if not _NAME_PATTERN.fullmatch(value):
            raise ValueError(f"suite 名称 {value!r} 只能包含小写字母、数字与连字符")
        return value

    @field_validator("workload", mode="before")
    @classmethod
    def _split_workload(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        return {
            "vars": raw.get("vars", {}),
            "id": raw.get("id"),
            "body": {k: v for k, v in raw.items() if k not in ("id", "vars")},
        }

    @model_validator(mode="after")
    def _check_cross_fields(self) -> "SuiteSpec":
        """跨字段联合语义校验。

        校验项包括：
        1. sweep.workload 变量一致性：扫描的变量必须预先在 workload.vars 中声明，防止变量
           名拼写错误；
        2. 引擎特异性约束：
           - scheduler: 必须明确指定 max_running_requests（在 system 基线或 sweep.system
             中）；
             token-budget 要求生效的 batching_method 全部为 continuous-batching，且
             token_budget 不小于每个生效的
             max_running_requests（与 engine.config.validate_engine_config 同一约束，在展
             开前提前拒绝）；
           - lockstep: 严格限制仅走固定批次和 Dense 路径，禁止使用 scheduler 特性
             （如并发容量、PagedKV、Continuous Batching、token-budget 等）。
        """
        # 1. 检查 sweep.workload 变量是否存在于 workload.vars 中
        template_vars = self.workload.vars
        sweep_workload = self.sweep.workload
        swept_names = (
            set(sweep_workload)
            if isinstance(sweep_workload, dict)
            else {key for scenario in sweep_workload for key in scenario}
        )
        unknown = swept_names - template_vars.keys()
        if unknown:
            raise ValueError(
                f"sweep.workload 引用了未在 workload.vars 中声明的变量: {sorted(unknown)}"
            )

        # 2. 计算实际生效的系统维度取值集合（sweep.system 显式覆盖基线 system，缺省字段从
        #    基线继承）
        effective_caching_specs = self.effective_sweep_caching_specs
        effective_batching_methods = self.effective_sweep_batching_methods
        effective_scheduler_specs = self.effective_sweep_scheduler_specs
        effective_cudagraph_modes = self.effective_sweep_cudagraph_modes
        effective_speculative_specs = self.effective_sweep_speculative_specs

        # 3. 根据引擎类别校验对应特性的支持边界
        if isinstance(self.system.engine_mode, SchedulerEngineSpec):
            self._check_scheduler(
                effective_caching_specs,
                effective_batching_methods,
                effective_scheduler_specs,
                effective_cudagraph_modes,
                effective_speculative_specs,
            )
        else:
            self._check_lockstep(
                effective_caching_specs,
                effective_batching_methods,
                effective_scheduler_specs,
                effective_cudagraph_modes,
                effective_speculative_specs,
            )
        return self

    def _check_scheduler(
        self,
        effective_caching_specs: list[CachingSpec],
        effective_batching_methods: list[BatchingMethod],
        effective_scheduler_specs: list[SchedulerSpec],
        effective_cudagraph_modes: list[CudaGraphMode],
        effective_speculative_specs: list[SpeculativeSpec | None],
    ) -> None:
        if any(spec.max_running_requests is None for spec in effective_scheduler_specs):
            raise ValueError(
                "scheduler suite 必须提供 max_running_requests"
                "（在 system.scheduler_spec 或 sweep.system.scheduler_spec 中指定）"
            )
        if any(m != "none" for m in effective_cudagraph_modes) and any(
            not isinstance(c, PagedCacheSpec) for c in effective_caching_specs
        ):
            raise ValueError(
                "cudagraph_mode 要求生效的 caching_spec 全部为 paged-kv-cache"
            )

        active_speculative_specs = [
            s for s in effective_speculative_specs if s is not None
        ]
        if active_speculative_specs:
            if any(s.num_speculative_tokens is None for s in active_speculative_specs):
                raise ValueError(
                    "speculative_spec 必须提供 num_speculative_tokens"
                    "（在 system.speculative_spec 或 sweep.system.speculative_spec 中指定）"
                )
            if any(
                s.draft_revision is not None and s.draft_model is None
                for s in active_speculative_specs
            ):
                raise ValueError("指定 draft_revision 时必须同时指定 draft_model")
            if any(not isinstance(c, PagedCacheSpec) for c in effective_caching_specs):
                raise ValueError(
                    "speculative_spec 要求生效的 caching_spec 全部为 paged-kv-cache"
                )
            if any(
                method is not BatchingMethod.CONTINUOUS
                for method in effective_batching_methods
            ):
                raise ValueError(
                    "speculative_spec 要求生效的 batching_method 全部为 continuous-batching"
                )
            if any(
                not isinstance(spec.batching_policy, RaggedBatchSpec)
                for spec in effective_scheduler_specs
            ):
                raise ValueError(
                    "speculative_spec 要求生效的 batching_policy 全部为 ragged-batch"
                )

        budgeted_specs = [
            spec
            for spec in effective_scheduler_specs
            if isinstance(spec.batching_policy, BudgetedBatchingPolicySpec)
        ]
        if not budgeted_specs:
            return
        if any(
            method is not BatchingMethod.CONTINUOUS
            for method in effective_batching_methods
        ):
            kinds = sorted({spec.batching_policy.kind for spec in budgeted_specs})
            raise ValueError(
                f"{'/'.join(kinds)} 调度策略要求生效的 batching_method 全部为 continuous-batching"
            )
        paged_only_specs = [
            spec
            for spec in budgeted_specs
            if isinstance(spec.batching_policy, (ChunkedPrefillSpec, RaggedBatchSpec))
        ]
        if paged_only_specs and any(
            not isinstance(c, PagedCacheSpec) for c in effective_caching_specs
        ):
            kinds = sorted({spec.batching_policy.kind for spec in paged_only_specs})
            raise ValueError(
                f"{'/'.join(kinds)} 调度策略要求生效的 caching_spec 全部为 paged-kv-cache"
            )
        for spec in budgeted_specs:
            assert spec.max_running_requests is not None
            assert isinstance(spec.batching_policy, BudgetedBatchingPolicySpec)
            if spec.batching_policy.token_budget < spec.max_running_requests:
                raise ValueError(
                    f"token_budget={spec.batching_policy.token_budget} "
                    f"不能小于生效的 max_running_requests={spec.max_running_requests}"
                )

    def _check_lockstep(
        self,
        effective_caching_specs: list[CachingSpec],
        effective_batching_methods: list[BatchingMethod],
        effective_scheduler_specs: list[SchedulerSpec],
        effective_cudagraph_modes: list[CudaGraphMode],
        effective_speculative_specs: list[SpeculativeSpec | None],
    ) -> None:
        if any(s.max_running_requests is not None for s in effective_scheduler_specs):
            raise ValueError("lockstep suite 不支持 max_running_requests")
        for s in effective_scheduler_specs:
            if isinstance(s.batching_policy, BudgetedBatchingPolicySpec):
                raise ValueError(
                    f"lockstep suite 不支持 {s.batching_policy.kind} 调度策略"
                )
        if any(isinstance(c, PagedCacheSpec) for c in effective_caching_specs):
            raise ValueError("lockstep suite 不支持 paged-kv-cache")
        if any(m != "none" for m in effective_cudagraph_modes):
            raise ValueError("lockstep suite 不支持 cudagraph_mode")
        if any(s is not None for s in effective_speculative_specs):
            raise ValueError("lockstep suite 不支持 speculative_spec")
        if BatchingMethod.CONTINUOUS in effective_batching_methods:
            raise ValueError("lockstep suite 不支持 continuous-batching")
        if self.execution.interleave:
            raise ValueError("lockstep suite 不支持 execution.interleave")
        if self.comparison is not None:
            raise ValueError("lockstep suite 不支持 comparison")
        for check in self.checks:
            if check == "free_batch_slot_at_t0" or isinstance(
                check, MinMaxRunningRequestsCheck
            ):
                raise ValueError(f"lockstep suite 不支持检查 {check!r}")


def suite_json_schema() -> dict[str, Any]:
    """导出供 IDE 补全用的 JSON Schema（描述 YAML 文件形状，而非插值后的内部模型）。

    与内部模型的差异：允许 `extends`；`workload` 含 ${var} 占位符，无法静态强类型化，因此
    只约束 id / vars / groups
    的外形（单组字段见 `$defs.RequestGroupSpec`，仅作文档参考）；`required` 仅 name，
    其余字段可由 extends 继承。
    """
    schema = SuiteSpec.model_json_schema()
    schema["title"] = "mini-infra benchmark suite"
    schema["required"] = ["name"]
    schema["properties"]["extends"] = {
        "type": "string",
        "description": "相对当前文件的基底 YAML 路径（映射深合并，列表整体替换）",
    }
    schema["properties"]["workload"] = {
        "type": "object",
        "required": ["id"],
        "properties": {
            "id": {"type": "string", "description": "workload_id，可含 ${var}"},
            "vars": {
                "type": "object",
                "description": "可被 sweep.workload 覆盖的变量",
            },
            "groups": {
                "type": "array",
                "items": {
                    "type": "object",
                    "description": "字段含义见 $defs.RequestGroupSpec（值可用 ${var} 占位）",
                },
                "description": "请求组，按顺序拼接",
            },
        },
        "description": "单组可省略 groups，把 count / prompt_len / prompts / output_len / arrival_ms 平铺在此处；值中可用 ${var}",
    }
    group_schema = TypeAdapter(RequestGroupSpec).json_schema()
    schema["$defs"].update(group_schema.pop("$defs", {}))
    schema["$defs"]["RequestGroupSpec"] = group_schema
    schema["$defs"].pop("WorkloadTemplate", None)
    return schema


__all__ = [
    "CheckSpec",
    "ComparisonSpec",
    "MetricSpec",
    "MinMaxRunningRequestsCheck",
    "PagedCacheSpec",
    "SchedulerEngineSpec",
    "SuiteEngine",
    "SuiteSpec",
    "SweepSpec",
    "SystemSpec",
    "SystemSweepSpec",
    "WorkloadTemplate",
    "suite_json_schema",
]
