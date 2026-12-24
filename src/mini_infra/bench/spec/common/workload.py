"""通用 Workload 解析与变量插值（纯 CPU）。"""

from __future__ import annotations

import copy
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mini_infra.bench.cases import (
    PromptSource,
    RequestGroup,
    SyntheticPrompts,
    TextPrompts,
    _check_request_groups,
)
from mini_infra.bench.spec.common.lengths import expand_arrival, expand_length
from mini_infra.bench.spec.common.schema import (
    SyntheticRequestGroupSpec,
    TextRequestGroupSpec,
    WorkloadSpec,
    normalize_workload_body,
)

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


def resolve_workload_body(
    workload_id: str,
    body: dict[str, Any],
    variables: dict[str, Any],
    context: str,
) -> ResolvedWorkloadSpec:
    """插值、校验并展开一份 workload（id 与 body 均可含 ${var}），返回逐请求数值。

    context 仅用于错误信息（如 `suite demo` 或 `release scheduler/small`）。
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

    rng = (
        random.Random(parsed.seed * 1000 + parsed.seed_salt)
        if parsed.seed is not None
        else None
    )
    budgets: list[int] = []
    arrivals: list[float] = []
    request_groups: list[RequestGroup] = []

    if isinstance(parsed.groups[0], SyntheticRequestGroupSpec):
        prompt_lens: list[int] = []
        for group in parsed.groups:
            assert isinstance(group, SyntheticRequestGroupSpec)
            start = len(budgets)
            prompt_lens.extend(expand_length(group.prompt_len, group.count, rng))
            budgets.extend(expand_length(group.output_len, group.count, rng))
            arrivals.extend(expand_arrival(group.arrival_ms, group.count, rng))
            if group.name is not None:
                request_groups.append(RequestGroup(group.name, start, len(budgets)))
        prompt_source: PromptSource = SyntheticPrompts(
            prompt_lens=tuple(prompt_lens),
            global_shared_prefix_len=parsed.global_shared_prefix_len,
        )
    else:
        prompts: list[str] = []
        for group in parsed.groups:
            assert isinstance(group, TextRequestGroupSpec)
            start = len(budgets)
            count = group.effective_count
            prompts.extend(expand_prompts(group.prompts, count))
            budgets.extend(expand_length(group.output_len, count, rng))
            arrivals.extend(expand_arrival(group.arrival_ms, count, rng))
            if group.name is not None:
                request_groups.append(RequestGroup(group.name, start, len(budgets)))
        prompt_source = TextPrompts(prompts=tuple(prompts))

    return ResolvedWorkloadSpec(
        workload_id=resolved_id,
        prompt_source=prompt_source,
        output_budgets=tuple(budgets),
        arrival_ms=tuple(arrivals),
        request_groups=tuple(request_groups),
    )


__all__ = [
    "ResolvedWorkloadSpec",
    "expand_prompts",
    "interpolate",
    "resolve_workload_body",
]
