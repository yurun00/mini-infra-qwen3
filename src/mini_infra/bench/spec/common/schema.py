"""跨 spec 共享的基础 schema（Pydantic v2，纯 CPU）。

定义长度/到达时间分布、单组/多组负载规范、执行参数与基础校验标量，供 suite 与 release 共同
继承与引用。
"""

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

from mini_infra.bench.cases import CaseDimension
from mini_infra.config import (
    AttentionBackendKind,
    BatchingMethod,
    ChunkedPrefillConfig,
    CudaGraphMode,
    DenseCacheConfig,
    EngineConfig,
    EvictionPolicyKind,
    KVOffloadingConfig,
    NoCacheConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    SpeculativeConfig,
    SpeculativeMethod,
    TokenBudgetConfig,
)

SuiteEngine = Literal["scheduler", "lockstep"]


# 严格正整数 / 非负整数 / 严格正浮点数：拒绝 YAML 中的布尔值与字符串隐式转换。
PositiveInt = Annotated[int, Field(strict=True, gt=0)]
NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
PositiveFloat = Annotated[float, Field(strict=True, gt=0.0)]
NonNegativeFloat = Annotated[float, Field(ge=0.0)]
NonEmptyStr = Annotated[str, Field(strict=True, min_length=1)]
NonBlankStr = Annotated[str, Field(strict=True, pattern=r"\S")]
RequestGroupName = Annotated[str, Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_-]*$")]

_LADDER_REQUESTS = 4


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    def inherit_from(self, base: "_Strict") -> Any:
        """若与 base 同类型，用 base 递归补齐当前实例未显式指定的字段；否则原样返回
        self。"""
        if type(self) is not type(base):
            return self
        merged: dict[str, Any] = {}
        for name in type(self).model_fields:
            self_val = getattr(self, name)
            base_val = getattr(base, name)
            if name not in self.model_fields_set or self_val is None:
                merged[name] = base_val
            elif isinstance(self_val, _Strict) and isinstance(base_val, _Strict):
                merged[name] = self_val.inherit_from(base_val)
            else:
                merged[name] = self_val
        return type(self)(**merged)


# --------------------------------------------------------------------------- 长度分布


class ConstantLength(_Strict):
    """所有请求相同长度；lockstep 中保持标量（广播）语义。"""

    kind: Literal["constant"] = "constant"
    value: PositiveInt


class ExplicitLength(_Strict):
    """逐请求显式长度列表；长度必须等于组内 count。"""

    kind: Literal["explicit"] = "explicit"
    values: Annotated[list[PositiveInt], Field(min_length=1)]


class AlternatingLength(_Strict):
    """第 0、2、4… 个请求取 values[0]，第 1、3、5… 个请求取 values[1]。"""

    kind: Literal["alternating"] = "alternating"
    values: Annotated[list[PositiveInt], Field(min_length=2, max_length=2)]


class LadderLength(_Strict):
    """阶梯稀疏分布 [max(floor, m//8), max(floor, m//4), max(floor, m//2), m]；要求组内
    count == 4。"""

    kind: Literal["ladder"] = "ladder"
    max: PositiveInt
    floor: PositiveInt = 1


class LogUniformLength(_Strict):
    """分层对数均匀分布（Stratified Log-Uniform）+ 随机打乱：短/中请求居多、长尾并存的偏态
    长度；需要 workload.seed。"""

    kind: Literal["log_uniform"] = "log_uniform"
    min: PositiveInt
    max: PositiveInt

    @model_validator(mode="after")
    def _check_range(self) -> "LogUniformLength":
        if self.min > self.max:
            raise ValueError(
                f"log_uniform 要求 min <= max，实际为 {self.min} > {self.max}"
            )
        return self


def _normalize_length(raw: Any) -> Any:
    if isinstance(raw, bool):
        raise ValueError("长度不能是布尔值")
    if isinstance(raw, int):
        return {"kind": "constant", "value": raw}
    if isinstance(raw, list):
        return {"kind": "explicit", "values": raw}
    if isinstance(raw, dict) and len(raw) == 1 and "kind" not in raw:
        ((key, value),) = raw.items()
        if key == "alternating":
            return {"kind": "alternating", "values": value}
        if key == "ladder":
            if not isinstance(value, dict):
                raise ValueError("ladder 需要 {max: <int>, floor: <int>} 形式的映射")
            return {"kind": "ladder", **value}
        if key == "log_uniform":
            if not isinstance(value, dict):
                raise ValueError("log_uniform 需要 {min: <int>, max: <int>} 形式的映射")
            return {"kind": "log_uniform", **value}
    return raw


LengthSpec = Annotated[
    ConstantLength | ExplicitLength | AlternatingLength | LadderLength | LogUniformLength,
    Field(discriminator="kind"),
    BeforeValidator(_normalize_length),
]


# --------------------------------------------------------------------------- 到达过程


class ConstantArrival(_Strict):
    """组内所有请求在同一逻辑时刻到达（默认 0 ms，即同时到达）。"""

    kind: Literal["constant"] = "constant"
    value: NonNegativeFloat = 0.0


class ExplicitArrival(_Strict):
    kind: Literal["explicit"] = "explicit"
    values: Annotated[list[NonNegativeFloat], Field(min_length=1)]


class IntervalArrival(_Strict):
    """等间隔到达：第 i 个请求在 i * interval_ms。"""

    kind: Literal["interval"] = "interval"
    interval_ms: NonNegativeFloat


class PoissonArrival(_Strict):
    """带初始突发的泊松过程：前 initial_burst 个请求在 0 ms，其后为指数间隔（夹在 [5, 3×均
    值] ms）；需要 seed。"""

    kind: Literal["poisson"] = "poisson"
    initial_burst: PositiveInt
    mean_interval_ms: Annotated[float, Field(gt=0.0)]


def _normalize_arrival(raw: Any) -> Any:
    if isinstance(raw, bool):
        raise ValueError("到达时间不能是布尔值")
    if isinstance(raw, int | float):
        return {"kind": "constant", "value": raw}
    if isinstance(raw, list):
        return {"kind": "explicit", "values": raw}
    if (
        isinstance(raw, dict)
        and len(raw) == 1
        and "kind" not in raw
        and "interval" in raw
    ):
        return {"kind": "interval", "interval_ms": raw["interval"]}
    if isinstance(raw, dict) and len(raw) == 1 and "kind" not in raw and "poisson" in raw:
        if not isinstance(raw["poisson"], dict):
            raise ValueError(
                "poisson 需要 {initial_burst: <int>, mean_interval_ms: <float>} 形式的映射"
            )
        return {"kind": "poisson", **raw["poisson"]}
    return raw


ArrivalSpec = Annotated[
    ConstantArrival | ExplicitArrival | IntervalArrival | PoissonArrival,
    Field(discriminator="kind"),
    BeforeValidator(_normalize_arrival),
]


def _normalize_prompts(raw: Any) -> Any:
    if isinstance(raw, str):
        return [raw]
    return raw


PromptsSpec = Annotated[
    list[NonEmptyStr],
    Field(min_length=1),
    BeforeValidator(_normalize_prompts),
]


# --------------------------------------------------------------------------- 请求负载与执
# 行


class _BaseRequestGroupSpec(_Strict):
    """单个请求组的公共声明：具名切片名、输出预算与到达时间分布。"""

    name: RequestGroupName | None = None
    output_len: LengthSpec
    arrival_ms: ArrivalSpec = ConstantArrival()

    def _validate_common_shapes(self, count: int) -> None:
        if (
            isinstance(self.output_len, ExplicitLength)
            and len(self.output_len.values) != count
        ):
            raise ValueError(
                f"output_len 显式列表长度 {len(self.output_len.values)} 必须等于 count={count}"
            )
        if isinstance(self.output_len, LadderLength) and count != _LADDER_REQUESTS:
            raise ValueError(f"output_len 的 ladder 要求 count == {_LADDER_REQUESTS}")
        if (
            isinstance(self.arrival_ms, ExplicitArrival)
            and len(self.arrival_ms.values) != count
        ):
            raise ValueError(
                f"arrival_ms 显式列表长度 {len(self.arrival_ms.values)} 必须等于 count={count}"
            )


class SharedPrefixSpec(_Strict):
    """合成请求组的可选共享前缀声明。

    同一 workload 中多个请求组复用相同 `id` 时共享确定性一致的前缀 Token 流，不同 `id`
    彼此隔离。
    """

    id: NonBlankStr
    length: PositiveInt


class SyntheticRequestGroupSpec(_BaseRequestGroupSpec):
    """合成长度分布请求组（持有必填 count 与 prompt_len，不含 prompts）。

    可选指定组级 `shared_prefix`（`{id, length}`）：同一 workload 中多个请求组可复用
    相同 `id` 共享精确前缀，不同 `id` 各自隔离。
    """

    count: PositiveInt
    prompt_len: LengthSpec
    shared_prefix: SharedPrefixSpec | None = None

    @model_validator(mode="after")
    def _check_synthetic_shapes(self) -> "SyntheticRequestGroupSpec":
        self._validate_common_shapes(self.count)
        if (
            isinstance(self.prompt_len, ExplicitLength)
            and len(self.prompt_len.values) != self.count
        ):
            raise ValueError(
                f"prompt_len 显式列表长度 {len(self.prompt_len.values)} 必须等于 count={self.count}"
            )
        if isinstance(self.prompt_len, LadderLength) and self.count != _LADDER_REQUESTS:
            raise ValueError(f"prompt_len 的 ladder 要求 count == {_LADDER_REQUESTS}")
        return self


PromptSamplingMode = Literal["sequential", "random_without_replacement"]


class TextRequestGroupSpec(_BaseRequestGroupSpec):
    """自然语言提示词请求组（持有必填 prompts，不含 prompt_len）。

    count 缺省时取 len(prompts)；显式指定 count 时对 prompts 按序循环广播，
    不整除或 count 小于 len(prompts) 时截断。
    """

    prompts: PromptsSpec
    count: PositiveInt | None = None

    @property
    def effective_count(self) -> int:
        return self.count if self.count is not None else len(self.prompts)

    @model_validator(mode="after")
    def _check_text_shapes(self) -> "TextRequestGroupSpec":
        if any(not p.strip() for p in self.prompts):
            raise ValueError("prompts 中每项都必须是非空字符串")
        self._validate_common_shapes(self.effective_count)
        return self


class PromptsFileRequestGroupSpec(_BaseRequestGroupSpec):
    """受控 JSONL 自然语言语料文件请求组（持有必填 prompts_file，不含 prompt_len /
    prompts）。

    count 缺省时读取文件全部条目；sampling="sequential" 按序循环广播或截断，
    sampling="random_without_replacement" 使用 workload 共享 RNG 无放回确定性抽样。
    """

    prompts_file: NonEmptyStr
    count: PositiveInt | None = None
    sampling: PromptSamplingMode = "sequential"

    @model_validator(mode="after")
    def _check_prompts_file_shapes(self) -> "PromptsFileRequestGroupSpec":
        if not self.prompts_file.strip():
            raise ValueError("prompts_file 不能为空白字符串")
        if self.count is not None:
            self._validate_common_shapes(self.count)
        return self


RequestGroupSpec = (
    SyntheticRequestGroupSpec | TextRequestGroupSpec | PromptsFileRequestGroupSpec
)


class WorkloadSpec(_Strict):
    """插值之后的具体请求负载（包含至少一个同类型请求组）。

    seed / seed_salt：随机分布（log_uniform / poisson / random_without_replacement）共用
    一个 `random.Random(seed * 1000 + seed_salt)`，按组顺序依次抽样，因此结果由种子严格确
    定。
    """

    groups: Annotated[list[RequestGroupSpec], Field(min_length=1)]
    seed: Annotated[int, Field(strict=True)] | None = None
    seed_salt: Annotated[int, Field(strict=True)] = 0

    @model_validator(mode="after")
    def _check_workload(self) -> "WorkloadSpec":
        has_text = any(
            isinstance(g, (TextRequestGroupSpec, PromptsFileRequestGroupSpec))
            for g in self.groups
        )
        has_synthetic = any(isinstance(g, SyntheticRequestGroupSpec) for g in self.groups)
        if has_text and has_synthetic:
            raise ValueError("同一 workload 中不可混用自然语言 prompts 与合成 prompt_len")

        stochastic = any(
            (
                isinstance(g, SyntheticRequestGroupSpec)
                and isinstance(g.prompt_len, LogUniformLength)
            )
            or (
                isinstance(g, PromptsFileRequestGroupSpec)
                and g.sampling == "random_without_replacement"
            )
            or isinstance(g.output_len, LogUniformLength)
            or isinstance(g.arrival_ms, PoissonArrival)
            for g in self.groups
        )
        if stochastic and self.seed is None:
            raise ValueError(
                "使用 log_uniform / poisson / random_without_replacement 时必须提供 workload.seed"
            )

        names = [g.name for g in self.groups if g.name is not None]
        if len(names) != len(set(names)):
            raise ValueError(f"workload.groups 中存在重复的组名: {names}")
        return self


_REQUEST_GROUP_FIELDS = (
    frozenset(SyntheticRequestGroupSpec.model_fields)
    | frozenset(TextRequestGroupSpec.model_fields)
    | frozenset(PromptsFileRequestGroupSpec.model_fields)
)


def normalize_workload_body(body: dict[str, Any]) -> dict[str, Any]:
    """单组简写（count / prompt_len / prompts / output_len / arrival_ms 平铺）归一化为
    groups。

    供 expand 阶段在插值完成后、模型校验前调用。
    """
    meta = {key: body[key] for key in ("seed", "seed_salt") if key in body}
    rest = {key: value for key, value in body.items() if key not in meta}
    if "groups" in rest:
        if _REQUEST_GROUP_FIELDS & rest.keys():
            raise ValueError(
                "groups 与单组简写字段（count / prompt_len / prompts / output_len / arrival_ms）"
                "不能同时出现"
            )
        return {**rest, **meta}
    return {"groups": [rest], **meta}


class ExecutionSpec(_Strict):
    warmup: Annotated[int, Field(strict=True, ge=0)] = 1
    repeats: PositiveInt = 3
    interleave: list[CaseDimension] = Field(default_factory=list)


class SloSpec(_Strict):
    """请求级服务延迟 SLO 阈值声明（仅 scheduler 套件支持，至少设置一项阈值）。"""

    ttft_ms: PositiveFloat | None = None
    tpot_ms: PositiveFloat | None = None
    end_to_end_ms: PositiveFloat | None = None

    @model_validator(mode="after")
    def _check_at_least_one(self) -> "SloSpec":
        if self.ttft_ms is None and self.tpot_ms is None and self.end_to_end_ms is None:
            raise ValueError("slo 至少需要声明 ttft_ms、tpot_ms 或 end_to_end_ms 之一")
        return self


# --------------------------------------------------------------------------- 被测系统


class LockstepEngineSpec(_Strict):
    """Lockstep 离线执行引擎（全批次同步推进，无调度队列与动态到达）。"""

    kind: Literal["lockstep"] = "lockstep"


class SchedulerEngineSpec(_Strict):
    """Scheduler 离散事件调度引擎（支持到达队列、Running 并发容量管理）。"""

    kind: Literal["scheduler"] = "scheduler"


def _normalize_engine(raw: Any) -> Any:
    """归一化 engine_mode 输入：将标量字符串提升为标准判别字典。"""
    if isinstance(raw, str):
        return {"kind": raw}
    return raw


EngineModeSpec = Annotated[
    LockstepEngineSpec | SchedulerEngineSpec,
    Field(discriminator="kind"),
    BeforeValidator(_normalize_engine),
]


class NoCacheSpec(_Strict):
    """不启用 KV Cache。"""

    kind: Literal["none"] = "none"

    @property
    def kv_cache_config(self) -> NoCacheConfig:
        return NoCacheConfig()


class DenseCacheSpec(_Strict):
    """Dense KV Cache（预分配连续 batch slot）。"""

    kind: Literal["dense-kv-cache"] = "dense-kv-cache"

    @property
    def kv_cache_config(self) -> DenseCacheConfig:
        return DenseCacheConfig()


class PagedCacheSpec(_Strict):
    """Paged KV Cache（physical block pool，按需动态分配；prefix_caching 开启跨请求复用
    cached block）。"""

    kind: Literal["paged-kv-cache"] = "paged-kv-cache"
    block_size: PositiveInt = PagedCacheConfig.block_size
    num_blocks: Annotated[int, Field(strict=True, ge=2)] | None = None
    prefix_caching: Annotated[bool, Field(strict=True)] = False

    @property
    def kv_cache_config(self) -> PagedCacheConfig:
        return PagedCacheConfig(
            block_size=self.block_size,
            num_blocks=self.num_blocks,
            is_prefix_caching_enabled=self.prefix_caching,
        )


def _normalize_caching(raw: Any) -> Any:
    """归一化 caching_spec 输入：将标量字符串提升为标准判别字典。"""
    if isinstance(raw, str):
        return {"kind": raw}
    return raw


CachingSpec = Annotated[
    NoCacheSpec | DenseCacheSpec | PagedCacheSpec,
    Field(discriminator="kind"),
    BeforeValidator(_normalize_caching),
]


class PrefillFirstSpec(_Strict):
    """prefill-first 单步组批策略（默认）：WaitingQueue 有可入场请求即整批 Prefill。"""

    kind: Literal["prefill-first"] = PrefillFirstConfig.kind

    @property
    def batching_policy(self) -> PrefillFirstConfig:
        return PrefillFirstConfig()


class TokenBudgetSpec(_Strict):
    """token-budget 单步组批策略：padded prompt token 预算限制单次 Prefill，并启用 decode
    protection。"""

    kind: Literal["token-budget"] = TokenBudgetConfig.kind
    token_budget: PositiveInt

    @property
    def batching_policy(self) -> TokenBudgetConfig:
        return TokenBudgetConfig(self.token_budget)


class ChunkedPrefillSpec(_Strict):
    """chunked-prefill 单步组批策略：padded chunk token 硬预算切分长 Prompt，并启用 decode
    protection。"""

    kind: Literal["chunked-prefill"] = ChunkedPrefillConfig.kind
    token_budget: PositiveInt

    @property
    def batching_policy(self) -> ChunkedPrefillConfig:
        return ChunkedPrefillConfig(self.token_budget)


class RaggedBatchSpec(_Strict):
    """ragged-batch 单步组批策略：统一 Token-Budget 范式，真实 Token 硬预算混批 Decode 与
    Prefill chunk。"""

    kind: Literal["ragged-batch"] = RaggedBatchConfig.kind
    token_budget: PositiveInt

    @property
    def batching_policy(self) -> RaggedBatchConfig:
        return RaggedBatchConfig(self.token_budget)


BudgetedBatchingPolicySpec = TokenBudgetSpec | ChunkedPrefillSpec | RaggedBatchSpec


def _normalize_batching_policy(raw: Any) -> Any:
    """归一化 batching_policy 输入：将标量字符串提升为标准判别字典。"""
    if isinstance(raw, str):
        return {"kind": raw}
    return raw


BatchingPolicySpec = Annotated[
    PrefillFirstSpec | TokenBudgetSpec | ChunkedPrefillSpec | RaggedBatchSpec,
    Field(discriminator="kind"),
    BeforeValidator(_normalize_batching_policy),
]


class SchedulerSpec(_Strict):
    """迭代级调度器配置声明（与 core.SchedulerConfig 对齐）。"""

    max_running_requests: PositiveInt | None = None
    batching_policy: BatchingPolicySpec = PrefillFirstSpec()

    @property
    def scheduler_config(self) -> SchedulerConfig:
        return SchedulerConfig(
            max_running_requests=self.max_running_requests,
            batching_policy=self.batching_policy.batching_policy,
        )


class SpeculativeSpec(_Strict):
    """Greedy Speculative Decoding 配置声明（与 core.SpeculativeConfig 对齐）。"""

    method: SpeculativeMethod = "draft-model"
    num_speculative_tokens: PositiveInt | None = None
    draft_model: NonBlankStr | None = None
    draft_revision: NonBlankStr | None = None

    def inherit_from(self, base: "_Strict | None") -> "SpeculativeSpec":
        """从基线 SpeculativeSpec 继承未显式指定的字段；切换不同 draft_model 时不跨模型
        继承 base.draft_revision。"""
        if not isinstance(base, SpeculativeSpec):
            return self
        method = self.method if "method" in self.model_fields_set else base.method
        num_spec = (
            self.num_speculative_tokens
            if "num_speculative_tokens" in self.model_fields_set
            and self.num_speculative_tokens is not None
            else base.num_speculative_tokens
        )
        if "draft_model" in self.model_fields_set and self.draft_model is not None:
            draft_model: str | None = self.draft_model
            if "draft_revision" in self.model_fields_set:
                draft_revision = self.draft_revision
            elif draft_model == base.draft_model:
                draft_revision = base.draft_revision
            else:
                draft_revision = None
        else:
            draft_model = base.draft_model
            draft_revision = (
                self.draft_revision
                if "draft_revision" in self.model_fields_set
                else base.draft_revision
            )
        return SpeculativeSpec(
            method=method,
            num_speculative_tokens=num_spec,
            draft_model=draft_model,
            draft_revision=draft_revision,
        )

    @property
    def speculative_config(self) -> SpeculativeConfig:
        if self.num_speculative_tokens is None:
            raise ValueError("speculative_spec 必须提供 num_speculative_tokens")
        if self.draft_revision is not None and self.draft_model is None:
            raise ValueError("指定 draft_revision 时必须同时指定 draft_model")
        return SpeculativeConfig(
            self.num_speculative_tokens,
            method=self.method,
            model=self.draft_model,
            revision=self.draft_revision,
        )


class KVOffloadingSpec(_Strict):
    """L2 Host CPU KV Cache Offloading 配置声明（与 config.KVOffloadingConfig 对齐）。"""

    num_cpu_blocks: PositiveInt | None = None
    sync_load_max_blocks: NonNegativeInt = 0
    eviction_policy: EvictionPolicyKind = "lru"

    def inherit_from(self, base: "_Strict | None") -> "KVOffloadingSpec":
        """从基线 KVOffloadingSpec 继承未显式指定的字段。"""
        if not isinstance(base, KVOffloadingSpec):
            return self
        return super().inherit_from(base)

    @property
    def kv_offloading_config(self) -> KVOffloadingConfig:
        if self.num_cpu_blocks is None:
            raise ValueError("kv_offloading_spec 必须提供 num_cpu_blocks")
        return KVOffloadingConfig(
            self.num_cpu_blocks,
            sync_load_max_blocks=self.sync_load_max_blocks,
            eviction_policy=self.eviction_policy,
        )


class SystemSpec(_Strict):
    engine_mode: EngineModeSpec
    batching_method: BatchingMethod
    caching_spec: CachingSpec = DenseCacheSpec()
    scheduler_spec: SchedulerSpec = SchedulerSpec()
    attention_backend: AttentionBackendKind = "eager"
    cudagraph_mode: CudaGraphMode = CudaGraphMode.NONE
    speculative_spec: SpeculativeSpec | None = None
    kv_offloading_spec: KVOffloadingSpec | None = None

    @property
    def default_engine_config(self) -> EngineConfig:
        """系统配置声明的默认 EngineConfig。"""
        return EngineConfig(
            self.caching_spec.kv_cache_config,
            batching_method=self.batching_method,
            scheduler_config=self.scheduler_spec.scheduler_config,
            attention_backend=self.attention_backend,
            cudagraph_mode=self.cudagraph_mode,
            speculative_config=(
                self.speculative_spec.speculative_config
                if self.speculative_spec is not None
                else None
            ),
            kv_offloading_config=(
                self.kv_offloading_spec.kv_offloading_config
                if self.kv_offloading_spec is not None
                else None
            ),
        )


# --------------------------------------------------------------------------- 语义检查守卫


class MinMaxRunningRequestsCheck(_Strict):
    min_max_running_requests: PositiveInt


class MinOutputLenCheck(_Strict):
    min_output_len: PositiveInt


CheckSpec = (
    Literal["free_batch_slot_at_t0"] | MinMaxRunningRequestsCheck | MinOutputLenCheck
)


__all__ = [
    "AlternatingLength",
    "ArrivalSpec",
    "BatchingPolicySpec",
    "BudgetedBatchingPolicySpec",
    "CachingSpec",
    "CheckSpec",
    "ChunkedPrefillSpec",
    "ConstantArrival",
    "ConstantLength",
    "DenseCacheSpec",
    "EngineModeSpec",
    "ExecutionSpec",
    "ExplicitArrival",
    "ExplicitLength",
    "IntervalArrival",
    "KVOffloadingSpec",
    "LadderLength",
    "LengthSpec",
    "LockstepEngineSpec",
    "LogUniformLength",
    "MinMaxRunningRequestsCheck",
    "MinOutputLenCheck",
    "NoCacheSpec",
    "NonEmptyStr",
    "NonNegativeFloat",
    "NonNegativeInt",
    "PagedCacheSpec",
    "PoissonArrival",
    "PositiveFloat",
    "PositiveInt",
    "PrefillFirstSpec",
    "PromptSamplingMode",
    "PromptsFileRequestGroupSpec",
    "PromptsSpec",
    "RaggedBatchSpec",
    "RequestGroupName",
    "RequestGroupSpec",
    "SchedulerEngineSpec",
    "SchedulerSpec",
    "SharedPrefixSpec",
    "SloSpec",
    "SpeculativeSpec",
    "SuiteEngine",
    "SyntheticRequestGroupSpec",
    "SystemSpec",
    "TextRequestGroupSpec",
    "TokenBudgetSpec",
    "WorkloadSpec",
    "_Strict",
    "normalize_workload_body",
]
