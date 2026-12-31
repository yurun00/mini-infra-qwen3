"""通用 Workload 解析与变量插值（纯 CPU）。"""

from __future__ import annotations

import copy
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard

from mini_infra.bench.cases import (
    PromptSource,
    RequestGroup,
    SharedPrefix,
    SyntheticPrompts,
    TextPrompts,
    _check_request_groups,
    load_prompts_jsonl,
)
from mini_infra.bench.spec.common.lengths import expand_arrival, expand_length
from mini_infra.bench.spec.common.schema import (
    PromptsFileRequestGroupSpec,
    RequestGroupSpec,
    SyntheticRequestGroupSpec,
    TextRequestGroupSpec,
    WorkloadSpec,
    normalize_workload_body,
)
from mini_infra.utils import assert_never

if TYPE_CHECKING:
    from mini_infra.bench.cases import WorkloadProfile

_PLACEHOLDER = re.compile(r"\$\{(\w+)\}")


@dataclass(frozen=True)
class ResolvedWorkloadSpec:
    """插值并展开后的具体请求负载规格（纯 CPU，不依赖 vocab 与 torch）。

    持有互斥的 prompt_source（SyntheticPrompts | TextPrompts）与确定性的逐请求输出预算、
    到达时间序列及具名请求组。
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

    def to_profile(self) -> WorkloadProfile:
        """转换为运行期轻量画像 WorkloadProfile。"""
        from mini_infra.bench.cases import WorkloadProfile

        return WorkloadProfile(
            workload_id=self.workload_id,
            prompt_source=self.prompt_source,
            output_budgets=self.output_budgets,
            arrival_ms=self.arrival_ms,
            request_groups=self.request_groups,
        )

    @classmethod
    def from_spec(
        cls,
        workload_id: str,
        spec: WorkloadSpec,
        *,
        context: str,
        base_dir: Path | None = None,
    ) -> ResolvedWorkloadSpec:
        """将已校验的 WorkloadSpec 按组顺序确定性抽样展开为 ResolvedWorkloadSpec。"""
        rng = (
            random.Random(spec.seed * 1000 + spec.seed_salt)
            if spec.seed is not None
            else None
        )
        group_sources: list[PromptSource] = []
        budgets: list[int] = []
        arrivals: list[float] = []
        request_groups: list[RequestGroup] = []

        for group in spec.groups:
            start = len(budgets)
            source = _expand_group_prompt_source(
                group,
                rng=rng,
                base_dir=base_dir,
                context=context,
            )
            count = source.num_requests
            group_sources.append(source)
            budgets.extend(expand_length(group.output_len, count, rng))
            arrivals.extend(expand_arrival(group.arrival_ms, count, rng))
            if group.name is not None:
                request_groups.append(RequestGroup(group.name, start, len(budgets)))

        prompt_source = _build_prompt_source(group_sources)
        return cls(
            workload_id=workload_id,
            prompt_source=prompt_source,
            output_budgets=tuple(budgets),
            arrival_ms=tuple(arrivals),
            request_groups=tuple(request_groups),
        )


def interpolate(node: Any, variables: dict[str, Any]) -> Any:
    """递归展开 ${var}：整值引用保留原类型（可替换为整个结构），内嵌引用按字符串拼接。"""

    def lookup(name: str) -> Any:
        if name not in variables:
            raise ValueError(f"未定义的变量 ${{{name}}}，可用变量: {sorted(variables)}")
        return variables[name]

    if isinstance(node, str):
        whole = _PLACEHOLDER.fullmatch(node)
        if whole is not None:
            return copy.deepcopy(lookup(whole.group(1)))
        return _PLACEHOLDER.sub(lambda m: str(lookup(m.group(1))), node)
    if isinstance(node, list):
        return [interpolate(item, variables) for item in node]
    if isinstance(node, dict):
        return {key: interpolate(value, variables) for key, value in node.items()}
    return node


def expand_prompts(prompts: Sequence[str], count: int) -> tuple[str, ...]:
    """将提示词序列按序循环广播至 count 条（不整除或 count < len(prompts) 时截断）。"""
    num_prompts = len(prompts)
    return tuple(prompts[i % num_prompts] for i in range(count))


def _resolve_prompts_file_path(raw_path: str, base_dir: Path | None) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path.resolve()
    root = base_dir if base_dir is not None else Path.cwd()
    return (root / path).resolve()


def _are_all_synthetic(
    parts: Sequence[PromptSource],
) -> TypeGuard[Sequence[SyntheticPrompts]]:
    return bool(parts) and all(isinstance(part, SyntheticPrompts) for part in parts)


def _are_all_text(parts: Sequence[PromptSource]) -> TypeGuard[Sequence[TextPrompts]]:
    return bool(parts) and all(isinstance(part, TextPrompts) for part in parts)


def _build_prompt_source(parts: Sequence[PromptSource]) -> PromptSource:
    """校验整组 PromptSource 同质性并按阵营归并为单个 PromptSource。"""
    if _are_all_synthetic(parts):
        return SyntheticPrompts.from_parts(parts)
    if _are_all_text(parts):
        return TextPrompts.from_parts(parts)
    raise ValueError("同一 workload 中不可混用自然语言 prompts 与合成 prompt_len")


def _expand_group_prompt_source(
    group: RequestGroupSpec,
    *,
    rng: random.Random | None,
    base_dir: Path | None,
    context: str,
) -> PromptSource:
    """按请求组类型将单组 Prompt 规格展开为对应的 PromptSource。"""
    match group:
        case SyntheticRequestGroupSpec():
            prompt_lens = expand_length(group.prompt_len, group.count, rng)
            if group.shared_prefix is not None:
                prefix = SharedPrefix(
                    prefix_id=group.shared_prefix.id,
                    length=group.shared_prefix.length,
                )
                return SyntheticPrompts(
                    prompt_lens=prompt_lens,
                    shared_prefixes=(prefix,) * group.count,
                )
            return SyntheticPrompts(prompt_lens=prompt_lens)
        case TextRequestGroupSpec():
            return TextPrompts(
                prompts=expand_prompts(group.prompts, group.effective_count)
            )
        case PromptsFileRequestGroupSpec():
            resolved_file = _resolve_prompts_file_path(group.prompts_file, base_dir)
            pool = load_prompts_jsonl(resolved_file)
            count = group.count if group.count is not None else len(pool)
            if group.count is None:
                group._validate_common_shapes(count)
            match group.sampling:
                case "random_without_replacement":
                    assert rng is not None
                    if count > len(pool):
                        raise ValueError(
                            f"{context}: count={count} 超过语料池大小 {len(pool)} ({resolved_file})"
                        )
                    indices = tuple(rng.sample(range(len(pool)), count))
                    prompts = tuple(pool[idx] for idx in indices)
                case "sequential":
                    indices = tuple(i % len(pool) for i in range(count))
                    prompts = expand_prompts(pool, count)
                case unreachable:
                    assert_never(unreachable)
            return TextPrompts(
                prompts=prompts,
                source_file=resolved_file,
                source_indices=indices,
            )
        case unreachable:
            assert_never(unreachable)


def resolve_workload_body(
    workload_id: str,
    body: dict[str, Any],
    variables: dict[str, Any],
    context: str,
    *,
    base_dir: Path | None = None,
) -> ResolvedWorkloadSpec:
    """插值、校验并展开一份 workload（id 与 body 均可含 ${var}），返回逐请求数值。

    context 仅用于错误信息（如 `suite demo` 或 `release scheduler/small`）；
    base_dir 用于解析 `prompts_file` 相对路径（缺省取当前工作目录）。
    """
    try:
        resolved_id = interpolate(workload_id, variables)
        if not isinstance(resolved_id, str) or not resolved_id:
            raise ValueError(
                f"workload.id 插值后必须是非空字符串，实际为 {resolved_id!r}"
            )
        parsed = WorkloadSpec.model_validate(
            normalize_workload_body(interpolate(body, variables))
        )
    except ValueError as err:
        raise ValueError(f"{context}: workload 非法: {err}") from err

    return ResolvedWorkloadSpec.from_spec(
        resolved_id, parsed, context=context, base_dir=base_dir
    )


__all__ = [
    "ResolvedWorkloadSpec",
    "expand_prompts",
    "interpolate",
    "resolve_workload_body",
]
