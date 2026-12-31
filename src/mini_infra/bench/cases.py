"""评测用例层（case）类型：用例身份键、对比规范与 Scheduler 最小单用例配置（纯 CPU，无
PyTorch 依赖）。

YAML suite 声明（bench.spec）与 Scheduler 执行层共同依赖本模块，故置于 bench 包顶层以避免
包级循环 import。
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from mini_infra.bench.format import format_lengths
from mini_infra.config import (
    AttentionBackendKind,
    BatchingMethod,
    BatchingPolicyKind,
    BudgetedBatchingPolicy,
    CudaGraphMode,
    DenseCacheConfig,
    EngineConfig,
    KVCacheConfig,
    KVCacheKind,
    KVOffloadingConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    SchedulerConfig,
    SpeculativeConfig,
    kv_cache_config_from_str,
    parse_attention_backend_kind,
    parse_batching_policy_kind,
    scheduler_config_from_str,
)
from mini_infra.core import (
    Request,
    make_requests,
)
from mini_infra.utils import assert_never

if TYPE_CHECKING:
    from mini_infra.engine.tokenizer import Qwen3Tokenizer

DEFAULT_WARMUP = 3
DEFAULT_REPEATS = 10

_ABBR_CACHE: dict[KVCacheKind, str] = {
    "none": "nocache",
    "dense-kv-cache": "dense",
    "paged-kv-cache": "paged",
}
_ABBR_BATCHING: dict[BatchingMethod, str] = {
    BatchingMethod.FIXED: "fb",
    BatchingMethod.CONTINUOUS: "cb",
}
_ABBR_POLICY: dict[BatchingPolicyKind, str] = {
    "token-budget": "budget",
    "chunked-prefill": "chunked",
    "ragged-batch": "ragged",
}
_ABBR_CUDAGRAPH: dict[CudaGraphMode, str] = {
    CudaGraphMode.FULL_DECODE: "cg(full)",
    CudaGraphMode.PIECEWISE: "cg(pw)",
    CudaGraphMode.FULL_AND_PIECEWISE: "cg(f+p)",
}


class ProfilingMode(str, Enum):
    """Profiler 性能剖析执行模式。"""

    DEDICATED_PASS = "dedicated-pass"
    ALL_REPEATS = "all-repeats"

    def __str__(self) -> str:
        return self.value


CaseDimensionValue = str | BatchingMethod | bool | int | None


class CaseDimension(str, Enum):
    """用例身份键（CaseKey）的正交特征维度枚举。

    对齐工业级基准测试（如 MLPerf / Prometheus 维度标签）规范：
    所有维度完全展平为一阶标量自变量，支持全局多维投影切片。
    """

    WORKLOAD_ID = "workload_id"
    CACHING_METHOD = "caching_method"
    BATCHING_METHOD = "batching_method"
    MAX_RUNNING_REQUESTS = "max_running_requests"
    BLOCK_SIZE = "block_size"
    NUM_BLOCKS = "num_blocks"
    PREFIX_CACHING = "prefix_caching"
    BATCHING_POLICY = "batching_policy"
    TOKEN_BUDGET = "token_budget"
    ATTENTION_BACKEND = "attention_backend"
    CUDAGRAPH_MODE = "cudagraph_mode"
    NUM_SPECULATIVE_TOKENS = "num_speculative_tokens"
    DRAFT_MODEL = "draft_model"
    DRAFT_REVISION = "draft_revision"
    KV_OFFLOAD_CPU_BLOCKS = "kv_offload_cpu_blocks"
    KV_OFFLOAD_SYNC_LOAD_MAX_BLOCKS = "kv_offload_sync_load_max_blocks"
    # TODO: 后续引入正交调度维度时在此平铺扩展（严禁塞入 BATCHING_POLICY）：
    # QUEUE_POLICY = "queue_policy"        # "fcfs" | "priority" | "srtf"
    # PREEMPTION_MODE = "preemption_mode"  # "recompute" | "swap"

    @classmethod
    def from_str(cls, name: str) -> CaseDimension:
        """将字符串解析为强类型 CaseDimension。"""
        cleaned = name.strip()
        try:
            return cls(cleaned)
        except ValueError as err:
            raise ValueError(
                f"未知的 interleave 特征维度: {name}，可选: {[d.value for d in cls]}"
            ) from err

    @classmethod
    def from_interleave_args(
        cls,
        raw: Sequence[str] | None,
        default: tuple[CaseDimension, ...],
    ) -> tuple[CaseDimension, ...]:
        """将 CLI 字符串参数解析为强类型 CaseDimension 元组。"""
        if raw is None:
            return default
        if not raw or "none" in raw:
            return ()
        return tuple(cls.from_str(f) for f in raw)


@dataclass(frozen=True, slots=True)
class CaseKey:
    """用例全局唯一身份键：聚合 workload_id、caching_method、batching_method、
    max_running_requests 等全展平维度。

    嵌套配置按 kind + 专属字段展平（caching_method + block_size / num_blocks /
    prefix_caching、batching_policy + token_budget）；
    新增维度取默认值时不进入 canonical_id / to_dict / 缩写名，保证既有用例身份与历史记录不
    变。

    符合现代推理评测规范：
    1. 不可变哈希（frozen=True）且纯标量正交存储
    2. 字段与 CaseDimension 1:1 严格同构反射（`getattr(self, d.value)`）
    3. 规范化机器标识（canonical_id）与人类展示（display_name）分离
    4. 动态维度投影（project）与字典映射（as_dimension_map）
    """

    workload_id: str
    caching_method: KVCacheKind = "dense-kv-cache"
    batching_method: BatchingMethod = BatchingMethod.NONE
    max_running_requests: int | None = None
    block_size: int | None = None
    num_blocks: int | None = None
    prefix_caching: bool = False
    batching_policy: BatchingPolicyKind = PrefillFirstConfig.kind
    token_budget: int | None = None
    attention_backend: AttentionBackendKind = "eager"
    cudagraph_mode: CudaGraphMode = CudaGraphMode.NONE
    num_speculative_tokens: int | None = None
    draft_model: str | None = None
    draft_revision: str | None = None
    kv_offload_cpu_blocks: int | None = None
    kv_offload_sync_load_max_blocks: int | None = None

    def __post_init__(self) -> None:
        if (
            self.draft_model is not None or self.draft_revision is not None
        ) and self.num_speculative_tokens is None:
            raise ValueError(
                "指定 draft_model / draft_revision 时必须同时指定 num_speculative_tokens"
            )
        if self.draft_revision is not None and self.draft_model is None:
            raise ValueError("指定 draft_revision 时必须同时提供 draft_model")
        if self.kv_offload_cpu_blocks is None:
            if self.kv_offload_sync_load_max_blocks is not None:
                raise ValueError(
                    "指定 kv_offload_sync_load_max_blocks 时必须同时指定 "
                    "kv_offload_cpu_blocks"
                )
        elif self.kv_offload_sync_load_max_blocks is None:
            object.__setattr__(self, "kv_offload_sync_load_max_blocks", 0)

    @property
    def engine_config(self) -> EngineConfig:
        """派生引擎运行所需的复合 EngineConfig 对象。"""
        speculative_config = (
            SpeculativeConfig(
                self.num_speculative_tokens,
                model=self.draft_model,
                revision=self.draft_revision,
            )
            if self.num_speculative_tokens is not None
            else None
        )
        if self.kv_offload_cpu_blocks is not None:
            assert self.kv_offload_sync_load_max_blocks is not None
            kv_offloading_config: KVOffloadingConfig | None = KVOffloadingConfig(
                self.kv_offload_cpu_blocks,
                sync_load_max_blocks=self.kv_offload_sync_load_max_blocks,
            )
        else:
            kv_offloading_config = None
        return EngineConfig(
            kv_cache_config=kv_cache_config_from_str(
                self.caching_method,
                block_size=self.block_size,
                num_blocks=self.num_blocks,
                is_prefix_caching_enabled=self.prefix_caching,
            ),
            batching_method=self.batching_method,
            scheduler_config=scheduler_config_from_str(
                self.batching_policy,
                max_running_requests=self.max_running_requests,
                token_budget=self.token_budget,
            ),
            attention_backend=self.attention_backend,
            cudagraph_mode=self.cudagraph_mode,
            speculative_config=speculative_config,
            kv_offloading_config=kv_offloading_config,
        )

    @property
    def _is_default_batching_policy(self) -> bool:
        return self.batching_policy == PrefillFirstConfig.kind

    @property
    def _is_default_attention_backend(self) -> bool:
        return self.attention_backend == "eager"

    @property
    def _is_default_cudagraph_mode(self) -> bool:
        return self.cudagraph_mode == "none"

    def value(self, dim: CaseDimension | str) -> CaseDimensionValue:
        """基于正交维度枚举的零分支反射提取。"""
        d = dim if isinstance(dim, CaseDimension) else CaseDimension(dim)
        return getattr(self, d.value)

    def project(
        self, dims: Iterable[CaseDimension | str]
    ) -> tuple[CaseDimensionValue, ...]:
        return tuple(self.value(d) for d in dims)

    def as_dimension_map(self) -> dict[CaseDimension, CaseDimensionValue]:
        """导出完整的正交特征标签映射（类似于指标系统的 Label-Set）。专供测试使用
        （Test-only）。"""
        return {dim: self.value(dim) for dim in CaseDimension}

    @property
    def canonical_id(self) -> str:
        """机器友好的规范化唯一标识符（符合 MLPerf Slug 规范，无空格和特殊符号）。"""
        parts = [
            f"workload={self.workload_id}",
            f"cache={self.caching_method}",
            f"batch={self.batching_method.value}",
        ]
        if self.max_running_requests is not None:
            parts.append(f"mrr={self.max_running_requests}")
        if self.block_size is not None:
            parts.append(f"block={self.block_size}")
        if self.num_blocks is not None:
            parts.append(f"num_blocks={self.num_blocks}")
        if self.prefix_caching:
            parts.append("prefix_caching=enabled")
        if not self._is_default_batching_policy:
            parts.append(f"sched={self.batching_policy}")
        if self.token_budget is not None:
            parts.append(f"budget={self.token_budget}")
        if not self._is_default_attention_backend:
            parts.append(f"attn={self.attention_backend}")
        if not self._is_default_cudagraph_mode:
            parts.append(f"cudagraph_mode={self.cudagraph_mode}")
        if self.draft_model is not None:
            parts.append(f"draft={self.draft_model.replace('/', '_')}")
        if self.draft_revision is not None:
            parts.append(f"draft_rev={self.draft_revision}")
        if self.num_speculative_tokens is not None:
            parts.append(f"spec_k={self.num_speculative_tokens}")
        if self.kv_offload_cpu_blocks is not None:
            parts.append(f"offload_cpu={self.kv_offload_cpu_blocks}")
        if (
            self.kv_offload_sync_load_max_blocks is not None
            and self.kv_offload_sync_load_max_blocks > 0
        ):
            parts.append(f"sync_load_max={self.kv_offload_sync_load_max_blocks}")
        return "/".join(parts)

    @property
    def display_name(self) -> str:
        return f"[{self.workload_id}] | {self.engine_config}"

    @property
    def abbreviated_workload_id(self) -> str:
        """提取 workload_id 各词前 3 个字符缩写，保留 '_' 分隔符（如 long_short_stress ->
        lon_sho_str）。"""
        parts = [p for p in self.workload_id.replace("-", "_").split("_") if p]
        return "_".join(p if p.isdigit() else p[:3] for p in parts)

    @property
    def abbreviated_engine_config(self) -> str:
        """提取可读的紧凑策略短标签，保留 '+' 分隔符（如
        dense-kv-cache+continuous-batching -> dense+cb）。

        非默认组批策略、attention backend、cuda graph、speculative 与 kv offloading
        按固定顺序追加（如 paged+pc+cb+ragged+flash+cg(f+p)+offload）。
        """
        parts = [_ABBR_CACHE[self.caching_method]]
        if self.prefix_caching:
            parts.append("pc")
        if self.batching_method in _ABBR_BATCHING:
            parts.append(_ABBR_BATCHING[self.batching_method])
        if not self._is_default_batching_policy:
            parts.append(_ABBR_POLICY[self.batching_policy])
        if not self._is_default_attention_backend:
            parts.append(self.attention_backend)
        if not self._is_default_cudagraph_mode:
            parts.append(_ABBR_CUDAGRAPH[self.cudagraph_mode])
        if self.num_speculative_tokens is not None:
            parts.append("spec")
        if self.kv_offload_cpu_blocks is not None:
            parts.append("offload")
        return "+".join(parts)

    @property
    def abbreviated_param_tags(self) -> tuple[str, ...]:
        """提取所有已显式配置的数值/描述符短标签元组（统一 snake_case 键名，供
        abbreviated_display_name 与 ComparisonResult.format_summary 共享）。"""
        tags: list[str] = []
        if self.max_running_requests is not None:
            tags.append(f"mrr={self.max_running_requests}")
        if self.block_size is not None:
            tags.append(f"block={self.block_size}")
        if self.num_blocks is not None:
            tags.append(f"num_blocks={self.num_blocks}")
        if self.token_budget is not None:
            tags.append(f"budget={self.token_budget}")
        if self.draft_model is not None:
            short_draft = self.draft_model.rstrip("/").rsplit("/", 1)[-1]
            tags.append(f"draft={short_draft}")
        if self.draft_revision is not None:
            tags.append(f"draft_rev={self.draft_revision}")
        if self.num_speculative_tokens is not None:
            tags.append(f"spec_k={self.num_speculative_tokens}")
        if self.kv_offload_cpu_blocks is not None:
            tags.append(f"offload_cpu={self.kv_offload_cpu_blocks}")
        if (
            self.kv_offload_sync_load_max_blocks is not None
            and self.kv_offload_sync_load_max_blocks > 0
        ):
            tags.append(f"sync_max={self.kv_offload_sync_load_max_blocks}")
        return tuple(tags)

    @property
    def abbreviated_display_name(self) -> str:
        """提取用例键的紧凑终端显示名。

        如 [var_out_len] | dense+cb | mrr=16、[lon_sho_str] | paged+cb | mrr=16 |
        block=16 | num_blocks=64 或 [pre_bur] | paged+cb+budget | mrr=8 | block=16 |
        budget=512。
        """
        parts = [
            f"[{self.abbreviated_workload_id}]",
            self.abbreviated_engine_config,
            *self.abbreviated_param_tags,
        ]
        return " | ".join(parts)

    def __str__(self) -> str:
        return self.display_name

    def to_dict(self) -> dict[str, Any]:
        """导出全展平自变量字段字典。"""
        data: dict[str, Any] = {
            "workload_id": self.workload_id,
            "caching_method": self.caching_method,
            "batching_method": self.batching_method.value,
            "canonical_id": self.canonical_id,
        }
        if self.max_running_requests is not None:
            data["max_running_requests"] = self.max_running_requests
        if self.block_size is not None:
            data["block_size"] = self.block_size
        if self.num_blocks is not None:
            data["num_blocks"] = self.num_blocks
        if self.prefix_caching:
            data["prefix_caching"] = True
        if not self._is_default_batching_policy:
            data["batching_policy"] = self.batching_policy
        if self.token_budget is not None:
            data["token_budget"] = self.token_budget
        if not self._is_default_attention_backend:
            data["attention_backend"] = self.attention_backend
        if not self._is_default_cudagraph_mode:
            data["cudagraph_mode"] = CudaGraphMode.from_str(self.cudagraph_mode).value
        if self.num_speculative_tokens is not None:
            data["num_speculative_tokens"] = self.num_speculative_tokens
        if self.draft_model is not None:
            data["draft_model"] = self.draft_model
        if self.draft_revision is not None:
            data["draft_revision"] = self.draft_revision
        if self.kv_offload_cpu_blocks is not None:
            data["kv_offload_cpu_blocks"] = self.kv_offload_cpu_blocks
        if self.kv_offload_sync_load_max_blocks is not None:
            data["kv_offload_sync_load_max_blocks"] = self.kv_offload_sync_load_max_blocks
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CaseKey:
        """从字典反向重构 CaseKey。专供测试使用（Test-only）。"""
        return cls(
            workload_id=str(data["workload_id"]),
            caching_method=cast(KVCacheKind, str(data["caching_method"])),
            batching_method=BatchingMethod.from_str(str(data["batching_method"])),
            max_running_requests=(
                int(data["max_running_requests"])
                if data.get("max_running_requests") is not None
                else None
            ),
            block_size=int(data["block_size"])
            if data.get("block_size") is not None
            else None,
            num_blocks=int(data["num_blocks"])
            if data.get("num_blocks") is not None
            else None,
            prefix_caching=bool(data.get("prefix_caching", False)),
            batching_policy=parse_batching_policy_kind(data.get("batching_policy")),
            token_budget=int(data["token_budget"])
            if data.get("token_budget") is not None
            else None,
            attention_backend=(
                parse_attention_backend_kind(str(data["attention_backend"]))
                if data.get("attention_backend") is not None
                else "eager"
            ),
            cudagraph_mode=(
                CudaGraphMode.from_str(str(data["cudagraph_mode"]))
                if data.get("cudagraph_mode") is not None
                else CudaGraphMode.NONE
            ),
            num_speculative_tokens=(
                int(data["num_speculative_tokens"])
                if data.get("num_speculative_tokens") is not None
                else None
            ),
            draft_model=(
                str(data["draft_model"]) if data.get("draft_model") is not None else None
            ),
            draft_revision=(
                str(data["draft_revision"])
                if data.get("draft_revision") is not None
                else None
            ),
            kv_offload_cpu_blocks=(
                int(data["kv_offload_cpu_blocks"])
                if data.get("kv_offload_cpu_blocks") is not None
                else None
            ),
            kv_offload_sync_load_max_blocks=(
                int(data["kv_offload_sync_load_max_blocks"])
                if data.get("kv_offload_sync_load_max_blocks") is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class RequestGroup:
    """工作负载内单个具名请求组的左闭右开索引切片 [start, end)。"""

    name: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("RequestGroup.name 不能为空")
        if self.start < 0 or self.end <= self.start:
            raise ValueError(
                f"RequestGroup '{self.name}' 区间非法: [{self.start}, {self.end})"
            )


def _check_request_groups(
    request_groups: tuple[RequestGroup, ...], num_total_requests: int
) -> None:
    """校验工作负载内各具名请求组切片的边界与名称唯一性。"""
    seen: set[str] = set()
    for rg in request_groups:
        if rg.name in seen:
            raise ValueError(f"RequestGroup 存在重复名称: '{rg.name}'")
        seen.add(rg.name)
        if rg.end > num_total_requests:
            raise ValueError(
                f"RequestGroup '{rg.name}' 右边界 ({rg.end}) 超出 "
                f"num_total_requests ({num_total_requests})"
            )


@dataclass(frozen=True, slots=True)
class SharedPrefix:
    """合成 Prompt 的共享前缀值对象（纯标量：相同 prefix_id 复用同一确定性前缀流）。"""

    prefix_id: str
    length: int

    def __post_init__(self) -> None:
        if not self.prefix_id.strip():
            raise ValueError("SharedPrefix.prefix_id 必须为非空白字符串")
        if self.length <= 0:
            raise ValueError(f"SharedPrefix.length 必须大于 0，实际为 {self.length}")


@dataclass(frozen=True, slots=True)
class SyntheticPrompts:
    """合成伪随机 Prompt 来源：由逐请求长度与可选逐请求 SharedPrefix 决定（按需局部材
    质化）。

    `shared_prefixes` 为 None 表示整批请求均无共享前缀；非 None 时与 `prompt_lens`
    等长，单条元素为 `SharedPrefix` 表示复用该 `prefix_id` 对应前缀流，`None` 表示该
    请求无共享前缀。
    """

    kind: ClassVar[Literal["synthetic"]] = "synthetic"
    prompt_lens: tuple[int, ...]
    shared_prefixes: tuple[SharedPrefix | None, ...] | None = None

    def __post_init__(self) -> None:
        if not self.prompt_lens:
            raise ValueError("SyntheticPrompts.prompt_lens 不能为空")
        if any(length <= 0 for length in self.prompt_lens):
            raise ValueError("SyntheticPrompts.prompt_lens 每项必须大于 0")
        if self.shared_prefixes is not None:
            if len(self.shared_prefixes) != len(self.prompt_lens):
                raise ValueError(
                    f"SyntheticPrompts.shared_prefixes 长度 ({len(self.shared_prefixes)}) "
                    f"必须等于 prompt_lens 长度 ({len(self.prompt_lens)})"
                )
            for idx, (prefix, prompt_len) in enumerate(
                zip(self.shared_prefixes, self.prompt_lens)
            ):
                if prefix is not None and prefix.length > prompt_len:
                    raise ValueError(
                        f"shared_prefixes[{idx}].length ({prefix.length}) "
                        f"不能大于 prompt_lens[{idx}] ({prompt_len})"
                    )

    @property
    def num_requests(self) -> int:
        return len(self.prompt_lens)

    @classmethod
    def from_parts(cls, parts: Sequence[SyntheticPrompts]) -> SyntheticPrompts:
        """将多个合成 Prompt 分片合并为单个 SyntheticPrompts。"""
        if not parts:
            raise ValueError("SyntheticPrompts.from_parts 至少需要一个分片")
        prompt_lens = tuple(length for part in parts for length in part.prompt_lens)
        if all(part.shared_prefixes is None for part in parts):
            return cls(prompt_lens=prompt_lens)
        merged_prefixes: list[SharedPrefix | None] = []
        for part in parts:
            if part.shared_prefixes is not None:
                merged_prefixes.extend(part.shared_prefixes)
            else:
                merged_prefixes.extend([None] * part.num_requests)
        return cls(
            prompt_lens=prompt_lens,
            shared_prefixes=tuple(merged_prefixes),
        )


def load_prompts_jsonl(path: Path) -> tuple[str, ...]:
    """读取受控自然语言 Prompt JSONL（每行 JSON 对象须含非空字符串字段 `prompt`）。"""
    if not path.is_file():
        raise FileNotFoundError(f"prompts_file 不存在: {path}")
    prompts: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as err:
                raise ValueError(f"{path}:{line_no} 不是合法 JSON: {err}") from err
            if not isinstance(record, dict) or not isinstance(record.get("prompt"), str):
                raise ValueError(
                    f"{path}:{line_no} 必须是包含字符串字段 'prompt' 的 JSON 对象"
                )
            prompt_text = record["prompt"]
            if not prompt_text.strip():
                raise ValueError(f"{path}:{line_no} 的 'prompt' 不能为空白字符串")
            prompts.append(prompt_text)
    if not prompts:
        raise ValueError(f"prompts_file 不包含任何有效提示词: {path}")
    return tuple(prompts)


@dataclass(frozen=True, slots=True)
class TextPrompts:
    """自然语言文本 Prompt 来源：执行期按需经 Tokenizer 编码为真实 Token 序列。

    当由受控 JSONL 语料文件展开时，可选记录 `source_file` 与 `source_indices`，供 CLI
    以文件路径与下标透传而无需在命令行中展开长文本。
    """

    kind: ClassVar[Literal["text"]] = "text"
    prompts: tuple[str, ...]
    source_file: Path | None = None
    source_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.prompts:
            raise ValueError("TextPrompts.prompts 不能为空")
        if any(not p.strip() for p in self.prompts):
            raise ValueError("TextPrompts.prompts 中每项都必须是非空字符串")
        if self.source_indices:
            if self.source_file is None:
                raise ValueError("TextPrompts 指定 source_indices 时必须提供 source_file")
            if len(self.source_indices) != len(self.prompts):
                raise ValueError(
                    f"TextPrompts.source_indices 长度 ({len(self.source_indices)}) "
                    f"必须等于 prompts 长度 ({len(self.prompts)})"
                )

    @property
    def num_requests(self) -> int:
        return len(self.prompts)

    @classmethod
    def from_parts(cls, parts: Sequence[TextPrompts]) -> TextPrompts:
        """将多个自然语言 Prompt 分片按序合并为单个 TextPrompts。

        单分片时原样保留 `source_file` 与 `source_indices`；多分片拼接时清空文件溯源。
        """
        if not parts:
            raise ValueError("TextPrompts.from_parts 至少需要一个分片")
        if len(parts) == 1:
            return parts[0]
        return cls(prompts=tuple(prompt for part in parts for prompt in part.prompts))


PromptSource = SyntheticPrompts | TextPrompts


@dataclass(frozen=True)
class WorkloadProfile:
    """被测工作负载的轻量级请求画像（纯 CPU，不持有 Token ID）。

    prompt_source 以互斥和类型（SyntheticPrompts | TextPrompts）在类型层面表达合成长度
    负载与自然语言文本负载的互斥关系；request_groups 为该工作负载包含的具名请求组切片列
    表，供 Scheduler 按组聚合 group_metrics。
    """

    workload_id: str
    prompt_source: PromptSource
    output_budgets: tuple[int, ...]
    arrival_ms: tuple[float, ...]
    request_groups: tuple[RequestGroup, ...] = ()

    @property
    def num_total_requests(self) -> int:
        return self.prompt_source.num_requests

    def __post_init__(self) -> None:
        if not self.workload_id:
            raise ValueError("workload_id 不能为空")
        num_requests = self.num_total_requests
        if len(self.output_budgets) != num_requests:
            raise ValueError(
                f"output_budgets 长度 ({len(self.output_budgets)}) 与 "
                f"num_total_requests ({num_requests}) 不一致"
            )
        if len(self.arrival_ms) != num_requests:
            raise ValueError(
                f"arrival_ms 长度 ({len(self.arrival_ms)}) 与 "
                f"num_total_requests ({num_requests}) 不一致"
            )
        _check_request_groups(self.request_groups, num_requests)

    def to_payload(
        self,
        vocab_size: int,
        *,
        tokenizer: Qwen3Tokenizer | None = None,
    ) -> tuple[Request, ...]:
        """把工作负载画像按需装配为 Request 载荷元组（即用即弃，函数局部变量）。"""
        match self.prompt_source:
            case SyntheticPrompts(
                prompt_lens=prompt_lens,
                shared_prefixes=shared_prefixes,
            ):
                from mini_infra.bench.synthetic import make_sequences

                sequences = make_sequences(
                    prompt_lens,
                    vocab_size,
                    shared_prefixes=shared_prefixes,
                )
            case TextPrompts(prompts=prompts):
                if tokenizer is None:
                    raise ValueError("自然语言 prompts 工作负载材质化需要传入 tokenizer")
                sequences = [tokenizer.encode_chat_prompt(prompt) for prompt in prompts]
            case unreachable:
                assert_never(unreachable)
        return tuple(make_requests(sequences, self.output_budgets, self.arrival_ms))

    @classmethod
    def from_requests(
        cls, workload_id: str, requests: Sequence[Request]
    ) -> WorkloadProfile:
        """从已有的 Request 序列反向提取合成长度画像 WorkloadProfile。专供测试使用
        （Test-only）。"""
        return cls(
            workload_id=workload_id,
            prompt_source=SyntheticPrompts(
                prompt_lens=tuple(r.prompt_len for r in requests)
            ),
            output_budgets=tuple(r.max_new_tokens for r in requests),
            arrival_ms=tuple(r.arrival_ms for r in requests),
        )


@dataclass(frozen=True)
class BenchmarkCase:
    """全仓统一的评测最小单用例执行实体：包含输入负载与系统执行维度（纯 CPU，解耦具体词表
    与 Tensor）。"""

    workload_profile: WorkloadProfile
    batching_method: BatchingMethod = BatchingMethod.NONE
    kv_cache_config: KVCacheConfig = DenseCacheConfig()
    scheduler_config: SchedulerConfig = SchedulerConfig()
    attention_backend: AttentionBackendKind = "eager"
    cudagraph_mode: CudaGraphMode = CudaGraphMode.NONE
    speculative_config: SpeculativeConfig | None = None
    kv_offloading_config: KVOffloadingConfig | None = None
    suite_name: str | None = None
    engine: Literal["scheduler", "lockstep"] = "scheduler"

    def __post_init__(self) -> None:
        if (
            self.scheduler_config.max_running_requests is None
            and self.engine == "scheduler"
        ):
            object.__setattr__(
                self,
                "scheduler_config",
                replace(
                    self.scheduler_config,
                    max_running_requests=self.workload_profile.num_total_requests,
                ),
            )

    @property
    def engine_config(self) -> EngineConfig:
        return EngineConfig(
            kv_cache_config=self.kv_cache_config,
            batching_method=self.batching_method,
            scheduler_config=self.scheduler_config,
            attention_backend=self.attention_backend,
            cudagraph_mode=self.cudagraph_mode,
            speculative_config=self.speculative_config,
            kv_offloading_config=self.kv_offloading_config,
        )

    @property
    def workload_id(self) -> str:
        return self.workload_profile.workload_id

    @property
    def key(self) -> CaseKey:
        paged = (
            self.kv_cache_config
            if isinstance(self.kv_cache_config, PagedCacheConfig)
            else None
        )
        policy = self.scheduler_config.batching_policy
        budget = policy if isinstance(policy, BudgetedBatchingPolicy) else None
        return CaseKey(
            workload_id=self.workload_id,
            caching_method=self.kv_cache_config.kind,
            batching_method=self.batching_method,
            max_running_requests=self.scheduler_config.max_running_requests,
            block_size=paged.block_size if paged is not None else None,
            num_blocks=paged.num_blocks if paged is not None else None,
            prefix_caching=paged is not None and paged.is_prefix_caching_enabled,
            batching_policy=policy.kind,
            token_budget=budget.token_budget if budget is not None else None,
            attention_backend=self.attention_backend,
            cudagraph_mode=self.cudagraph_mode,
            num_speculative_tokens=(
                self.speculative_config.num_speculative_tokens
                if self.speculative_config is not None
                else None
            ),
            draft_model=(
                self.speculative_config.model
                if self.speculative_config is not None
                else None
            ),
            draft_revision=(
                self.speculative_config.revision
                if self.speculative_config is not None
                else None
            ),
            kv_offload_cpu_blocks=(
                self.kv_offloading_config.num_cpu_blocks
                if self.kv_offloading_config is not None
                else None
            ),
            kv_offload_sync_load_max_blocks=(
                self.kv_offloading_config.sync_load_max_blocks
                if self.kv_offloading_config is not None
                else None
            ),
        )

    def format_summary(self) -> str:
        """格式化单用例配置摘要（供 `bench suites show` 预览）。"""
        if self.engine == "scheduler":
            return str(self.key)
        match self.workload_profile.prompt_source:
            case SyntheticPrompts(prompt_lens=prompt_lens):
                prompt_desc = f"prompt={format_lengths(prompt_lens)}"
            case TextPrompts(prompts=prompts):
                prompt_desc = f"prompts={len(prompts)}"
            case unreachable:
                assert_never(unreachable)
        return (
            f"[{self.workload_id}] | {self.engine_config} | batch={self.workload_profile.num_total_requests} "
            f"{prompt_desc} "
            f"max_new_tokens={format_lengths(self.workload_profile.output_budgets)}"
        )


__all__ = [
    "BenchmarkCase",
    "CaseDimension",
    "CaseDimensionValue",
    "CaseKey",
    "DEFAULT_REPEATS",
    "DEFAULT_WARMUP",
    "ProfilingMode",
    "PromptSource",
    "RequestGroup",
    "SharedPrefix",
    "SyntheticPrompts",
    "TextPrompts",
    "WorkloadProfile",
    "load_prompts_jsonl",
]
