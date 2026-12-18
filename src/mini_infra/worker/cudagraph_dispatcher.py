"""CUDA Graph 模式定义、分桶计算与运行期分派器（归属 ④ worker，纯 CPU 策略与查表）。

本模块不依赖 torch.cuda 运行时，以单一 CudaGraphMode(str, Enum) 统一表达引擎配置模式与
单步实际执行路径（NONE / FULL_DECODE / PIECEWISE），并由 CudaGraphDispatcher 统一生成
录制计划与运行期 O(1) 分派；GPU 录图、重放与显存池管理由 worker/cuda_graph.py 承担。
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mini_infra.worker.input_batch import SeqInput

# Full Decode 批大小上限与 Piecewise Token 上限：超出回落 eager，控制录制耗时与图显存。
_MAX_CUDAGRAPH_BATCH_SIZE = 512
_MAX_PIECEWISE_CUDAGRAPH_TOKENS = 1024


class CudaGraphMode(str, Enum):
    """CUDA Graph 模式（兼具引擎配置与单步实际执行 / 录制路径两种语义）。

    - NONE：关闭图捕获（单步走紧凑 eager）；
    - FULL_DECODE：纯单 Token 步按 cudagraph batch size 补齐整图重放；
    - PIECEWISE：按 cudagraph token size 分段录制 L+1 段非 Attention 图，层间紧凑
      Attention；
    - FULL_AND_PIECEWISE：仅作引擎配置——纯单 Token 步优先走 FULL_DECODE，其余步走
      PIECEWISE。
    """

    NONE = "none"
    FULL_DECODE = "full-decode"
    PIECEWISE = "piecewise"
    FULL_AND_PIECEWISE = "full-and-piecewise"

    @property
    def has_full(self) -> bool:
        """该模式是否启用 Full Decode 整步 CUDA Graph。"""
        return self in (CudaGraphMode.FULL_DECODE, CudaGraphMode.FULL_AND_PIECEWISE)

    @property
    def has_piecewise(self) -> bool:
        """该模式是否启用 Piecewise 分段 CUDA Graph。"""
        return self in (CudaGraphMode.PIECEWISE, CudaGraphMode.FULL_AND_PIECEWISE)

    @classmethod
    def from_str(cls, value: str | CudaGraphMode | None) -> CudaGraphMode:
        """将字符串或 None 解析为合法的 CudaGraphMode（None 视为 NONE）。"""
        if value is None:
            return cls.NONE
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError as err:
            raise ValueError(
                f"未知 cudagraph mode: {value}，可选: {[m.value for m in cls]}"
            ) from err

    def __str__(self) -> str:
        return self.value


def compute_cudagraph_batch_sizes(max_num_reqs: int) -> tuple[int, ...]:
    """按并发上限生成严格升序的 cudagraph batch size：[1, 2, 4] + 8 的倍数，并补入上限本
    身。

    上限取 min(max_num_reqs, 512)，保证 max_num_reqs <= 512 时任意 uniform decode 批次都有
    可用的图。
    """
    if max_num_reqs < 1:
        raise ValueError("max_num_reqs 必须大于 0")
    cap = min(max_num_reqs, _MAX_CUDAGRAPH_BATCH_SIZE)
    candidates = {1, 2, 4, *range(8, cap + 1, 8), cap}
    return tuple(sorted(size for size in candidates if size <= cap))


def _compute_cudagraph_token_sizes(max_num_tokens: int) -> tuple[int, ...]:
    """按单步最大 Token 数生成严格升序的 Piecewise cudagraph token size。

    阶梯密度：[1, 2, 4] + 8 步长（8..64）+ 16 步长（80..256）+ 64 步长（320..512）+
    128 步长（640..1024）+ cap = min(max_num_tokens, 1024)（上限 1024 共 31 桶，兼顾低
    Padding 与录制成本）。
    """
    if max_num_tokens < 1:
        raise ValueError("max_num_tokens 必须大于 0")
    cap = min(max_num_tokens, _MAX_PIECEWISE_CUDAGRAPH_TOKENS)
    candidates = {
        1,
        2,
        4,
        *range(8, 65, 8),
        *range(80, 257, 16),
        *range(320, 513, 64),
        *range(640, _MAX_PIECEWISE_CUDAGRAPH_TOKENS + 1, 128),
        cap,
    }
    return tuple(sorted(size for size in candidates if size <= cap))


def _validate_capture_sizes(
    sizes: Sequence[int], *, name: str, upper_bound: int | None
) -> tuple[int, ...]:
    """校验严格升序且落在合法容量范围内的分桶尺寸元组。"""
    result = tuple(sizes)
    if any(
        size < 1 or (upper_bound is not None and size > upper_bound) for size in result
    ) or list(result) != sorted(set(result)):
        bound_desc = f"[1, {upper_bound}]" if upper_bound is not None else ">= 1"
        raise ValueError(f"{name}={result} 必须严格升序且落在 {bound_desc}")
    return result


def _build_size_lookup(sizes: tuple[int, ...]) -> list[int]:
    """为严格升序桶表构建 O(1) 查表数组（下标 n -> 不小于 n 的最小桶尺寸）。"""
    if not sizes:
        return [0]
    max_size = sizes[-1]
    lookup = [0] * (max_size + 1)
    idx = 0
    for n in range(1, max_size + 1):
        if n > sizes[idx]:
            idx += 1
        lookup[n] = sizes[idx]
    return lookup


class CudaGraphDispatcher:
    """CUDA Graph 分派与分桶查表决策器（归属 ④ worker，与 InputBatch 缓冲管理解耦）。

    职责单一：
    - 校验并持有 Full Decode（batch_sizes）与 Piecewise（token_sizes）两类严格升序桶表；
    - 统一产出降序录制计划 capture_plan() 与运行期 O(1) 单步分派结果（NONE / FULL_DECODE /
      PIECEWISE），确保录制集合与运行期可分派集合严格同源。
    """

    def __init__(
        self,
        *,
        batch_sizes: Sequence[int] = (),
        token_sizes: Sequence[int] = (),
        max_num_reqs: int | None = None,
        max_num_tokens: int | None = None,
    ) -> None:
        self.batch_sizes: tuple[int, ...] = _validate_capture_sizes(
            batch_sizes, name="cudagraph_batch_sizes", upper_bound=max_num_reqs
        )
        self.token_sizes: tuple[int, ...] = _validate_capture_sizes(
            token_sizes, name="cudagraph_token_sizes", upper_bound=max_num_tokens
        )
        self.max_batch_size = self.batch_sizes[-1] if self.batch_sizes else 0
        self.max_token_size = self.token_sizes[-1] if self.token_sizes else 0
        self._batch_size_lookup = _build_size_lookup(self.batch_sizes)
        self._token_size_lookup = _build_size_lookup(self.token_sizes)

    @property
    def has_full(self) -> bool:
        """是否启用了 Full Decode 整步 CUDA Graph。"""
        return bool(self.batch_sizes)

    @property
    def has_piecewise(self) -> bool:
        """是否启用了 Piecewise 分段 CUDA Graph。"""
        return bool(self.token_sizes)

    def capture_plan(self) -> tuple[tuple[CudaGraphMode, int], ...]:
        """生成统一降序录制计划 ((mode, size), ...)，同尺寸先 PIECEWISE 后 FULL_DECODE。

        使最大图最先在共享 graph pool 占位，小图充分复用其中间激活显存，并保证录制集合与
        运行期可分派集合严格同源。
        """
        plan: list[tuple[CudaGraphMode, int]] = [
            *((CudaGraphMode.PIECEWISE, size) for size in self.token_sizes),
            *((CudaGraphMode.FULL_DECODE, size) for size in self.batch_sizes),
        ]
        plan.sort(
            key=lambda item: (item[1], item[0] is CudaGraphMode.PIECEWISE),
            reverse=True,
        )
        return tuple(plan)

    @classmethod
    def from_mode(
        cls,
        cudagraph_mode: CudaGraphMode | str,
        *,
        max_num_reqs: int,
        max_num_tokens: int,
    ) -> CudaGraphDispatcher:
        """按 cudagraph_mode 与并发 / Token 容量上限构建配对分派器。"""
        mode = CudaGraphMode.from_str(cudagraph_mode)
        return cls(
            batch_sizes=(
                compute_cudagraph_batch_sizes(max_num_reqs) if mode.has_full else ()
            ),
            token_sizes=(
                _compute_cudagraph_token_sizes(max_num_tokens)
                if mode.has_piecewise
                else ()
            ),
            max_num_reqs=max_num_reqs,
            max_num_tokens=max_num_tokens,
        )

    def _dispatch(
        self,
        *,
        num_seqs: int,
        num_actual_tokens: int,
        max_query_len: int,
    ) -> tuple[CudaGraphMode, int | None]:
        """按本步形态决定单步 CUDA Graph 执行模式与目标补齐长度。

        Returns:
            (cudagraph_mode, padded_num_tokens):
            - (FULL_DECODE, padded_num_seqs): 整步含 Attention 走 Full Decode 图重放；
            - (PIECEWISE, padded_tokens):     非 Attention 骨干走 L+1 段 Piecewise 图，
                                              层间 Attention 保持真实紧凑长度图外执行；
            - (NONE, None):                   无需补齐，直接紧凑 eager 前向。
        """
        # 优先 FULL_DECODE：纯单 Token 步（max_query_len == 1）形状规整，Attention 可一起
        # 入图，整步仅 1 次 cudaGraphLaunch，发射开销低于 Piecewise（L+1 段图 + L 次图外
        # Attention）。
        is_uniform_decode = max_query_len == 1
        if self.has_full and is_uniform_decode and num_seqs <= self.max_batch_size:
            return CudaGraphMode.FULL_DECODE, self._batch_size_lookup[num_seqs]
        # 次选 PIECEWISE：Prefill / MIXED（q_len > 1）或未启用 / 超出 FULL_DECODE 桶时，
        # Attention 无法整图捕获，但非 Attention 骨干仍按 num_tokens 分段重放省发射。
        if self.has_piecewise and num_actual_tokens <= self.max_token_size:
            return CudaGraphMode.PIECEWISE, self._token_size_lookup[num_actual_tokens]
        # 兜底 NONE（eager）：未启用对应图模式，或大批量 Token 超桶上限（已偏 Compute-
        # Bound，继续录更大桶的显存与录制成本高于收益）。
        return CudaGraphMode.NONE, None

    def dispatch_seq_inputs(
        self, seq_inputs: Sequence[SeqInput]
    ) -> tuple[CudaGraphMode, int | None]:
        """直接基于单步 seq_inputs 判定执行模式与骨干补齐长度（未启用图时零遍历开销）。"""
        if not seq_inputs or not (self.has_full or self.has_piecewise):
            return CudaGraphMode.NONE, None
        num_actual_tokens = 0
        max_query_len = 0
        for _, token_ids, _, _ in seq_inputs:
            q_len = len(token_ids)
            num_actual_tokens += q_len
            if q_len > max_query_len:
                max_query_len = q_len
        return self._dispatch(
            num_seqs=len(seq_inputs),
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
        )


__all__ = [
    "CudaGraphDispatcher",
    "CudaGraphMode",
    "compute_cudagraph_batch_sizes",
]
