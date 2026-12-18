"""CUDA Graph 模式定义、分桶计算与运行期分派器（归属 ④ worker，纯 CPU 策略与查表）。

本模块不依赖 torch.cuda 运行时，专注四值模式（CudaGraphMode）、单步分派结果
（CudaGraphDispatch）、桶表生成与 O(1) 分派决策（CudaGraphDispatcher）；实际的 GPU
录图、重放与显存池管理由 worker/cuda_graph.py 承担。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from mini_infra.worker.input_batch import SeqInput

CudaGraphMode = Literal["none", "full-decode", "piecewise", "full-and-piecewise"]
CUDA_GRAPH_MODES: tuple[CudaGraphMode, ...] = (
    "none",
    "full-decode",
    "piecewise",
    "full-and-piecewise",
)
CudaGraphDispatch = Literal["eager", "full", "piecewise"]

# Full Decode 批大小上限与 Piecewise Token 上限：超出回落 eager，控制录制耗时与图显存。
_MAX_CUDAGRAPH_BATCH_SIZE = 512
_MAX_PIECEWISE_CUDAGRAPH_TOKENS = 1024


def parse_cudagraph_mode(value: str | None) -> CudaGraphMode:
    """将字符串解析为合法的 CudaGraphMode（None 视为默认的 none）。"""
    if value is None or value == "none":
        return "none"
    if value == "full-decode":
        return "full-decode"
    if value == "piecewise":
        return "piecewise"
    if value == "full-and-piecewise":
        return "full-and-piecewise"
    raise ValueError(f"未知 cudagraph mode: {value}，可选: {list(CUDA_GRAPH_MODES)}")


def has_full_decode_cudagraph(mode: CudaGraphMode) -> bool:
    """该模式是否启用 Full Decode 整步 CUDA Graph。"""
    return mode in ("full-decode", "full-and-piecewise")


def has_piecewise_cudagraph(mode: CudaGraphMode) -> bool:
    """该模式是否启用 Piecewise 分段 CUDA Graph。"""
    return mode in ("piecewise", "full-and-piecewise")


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
    - 预建 O(1) 查表，按单步 (num_seqs, num_actual_tokens, max_query_len) 决策执行路径
      （"full" / "piecewise" / "eager"）与目标补齐长度 padded_num_tokens；
    - 分派优先级：纯单 Token 步（max_query_len == 1）优先命中 Full Decode 整图；其余步在
      最大 Piecewise 桶内命中 Piecewise 分段图；未启用或超限时回落 "eager"。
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

    @classmethod
    def from_mode(
        cls,
        cudagraph_mode: CudaGraphMode,
        *,
        max_num_reqs: int,
        max_num_tokens: int,
    ) -> CudaGraphDispatcher:
        """按 cudagraph_mode 与并发 / Token 容量上限构建配对分派器。"""
        return cls(
            batch_sizes=(
                compute_cudagraph_batch_sizes(max_num_reqs)
                if has_full_decode_cudagraph(cudagraph_mode)
                else ()
            ),
            token_sizes=(
                _compute_cudagraph_token_sizes(max_num_tokens)
                if has_piecewise_cudagraph(cudagraph_mode)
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
    ) -> tuple[CudaGraphDispatch, int | None]:
        """按本步形态决定 CUDA Graph 分派模式与目标补齐长度。

        Returns:
            (cudagraph_dispatch, padded_num_tokens):
            - ("full", padded_num_seqs):      整步含 Attention 走 Full Decode 图重放；
            - ("piecewise", padded_tokens):   非 Attention 骨干走 L+1 段 Piecewise 图，
                                              层间 Attention 保持真实紧凑长度图外执行；
            - ("eager", None):                无需补齐，直接紧凑 eager 前向。
        """
        # 优先 full：纯单 Token 步（max_query_len == 1）形状规整，Attention 可一起入图，
        # 整步仅 1 次 cudaGraphLaunch，发射开销低于 Piecewise（L+1 段图 + L 次图外
        # Attention）。
        if max_query_len == 1 and num_seqs <= self.max_batch_size:
            return "full", self._batch_size_lookup[num_seqs]
        # 次选 piecewise：Prefill / MIXED（q_len > 1）或未启用 / 超出 full 桶时，
        # Attention 无法整图捕获，但非 Attention 骨干仍按 num_tokens 分段重放省发射。
        if num_actual_tokens <= self.max_token_size:
            return "piecewise", self._token_size_lookup[num_actual_tokens]
        # 兜底 eager：未启用对应图模式，或大批量 Token 超桶上限（已偏 Compute-Bound，
        # 继续录更大桶的显存与录制成本高于收益）。
        return "eager", None

    def dispatch_seq_inputs(
        self, seq_inputs: Sequence[SeqInput]
    ) -> tuple[CudaGraphDispatch, int | None]:
        """直接基于单步 seq_inputs 判定分派模式与骨干补齐长度（未启用图时零遍历开销）。"""
        if not seq_inputs or (self.max_batch_size == 0 and self.max_token_size == 0):
            return "eager", None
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
    "CUDA_GRAPH_MODES",
    "CudaGraphDispatch",
    "CudaGraphDispatcher",
    "CudaGraphMode",
    "compute_cudagraph_batch_sizes",
    "has_full_decode_cudagraph",
    "has_piecewise_cudagraph",
    "parse_cudagraph_mode",
]
