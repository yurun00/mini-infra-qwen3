"""骨干 CUDA Graph 录制与重放：Full Decode 整图与 Piecewise 分段图（归属 ④ worker）。

设计取舍：
- 四值模式（CudaGraphMode）：
  - none：全部步走 eager（baseline）；
  - full-decode：纯单 Token 步按 cudagraph batch size 补齐（padded decode）整图录制与重放
    （Attention 在图内，1 次 cudaGraphLaunch），Prefill / MIXED 步走 eager；
  - piecewise：全部步（含 Prefill / Chunked Prefill / MIXED / Decode）按 cudagraph
    token size 补齐 input_ids / position_ids，以 AttentionBackend 为切分点分段录制
    L + 1 段非 Attention 骨干图，段间仅对真实前缀 [:num_actual_tokens] 执行紧凑
    Attention（零 Padding Attention 计算、零 null block 写入）；
  - full-and-piecewise：纯单 Token 步走 Full Decode 整图，其余步（Prefill / MIXED）走
    Piecewise 分段图，两类图共享同一 graph pool。
- 共享显存池 + 降序录制：所有 Full / Piecewise 图共用一个 graph pool，按尺寸降序先预热
  后录制；Full Decode 输出经 weak_ref_tensor 脱钩 StorageImpl 引用计数后归还 pool 跨桶
  复用；Piecewise 段间中间状态经独立静态工作区（_PiecewiseWorkspace，位于 graph pool 之
  外）传递，每段录制函数返回 None 使图内临时激活即时归还 graph pool，避免跨段覆写；
- 零引用环：两类 wrapper 均不持有 model / PagedRunner 绑定引用，确保 gc.disable() 下
  引用计数即时释放 physical block pool 与 graph pool 显存。
"""

import contextlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from mini_infra.model.attention import AttentionBackend, AttentionMetadata, PagedKVPool
from mini_infra.worker.cudagraph_dispatcher import CudaGraphMode
from mini_infra.worker.input_batch import FullCaptureInputs, PiecewiseCaptureInputs

# 每个桶录制前的 eager 预热次数。
_NUM_CUDAGRAPH_WARMUPS = 1
# 进程级常驻录制流（按 CUDA 设备索引独占，warmup 与 capture 共享同一条流及 cuBLAS
# workspace，避免流池轮询复用或 capture 期才向 graph pool 切分 workspace）。
_CAPTURE_STREAMS_BY_DEVICE: dict[int, torch.cuda.Stream] = {}


def _active_non_default_stream(device: torch.device) -> torch.cuda.Stream | None:
    """若当前活跃流为非默认流（如 cudagraph_capture_stream 内），返回该流供
    torch.cuda.graph 复用；在默认流上返回 None 以交由 PyTorch 默认录制流处理。"""
    curr_stream = torch.cuda.current_stream(device)
    if curr_stream == torch.cuda.default_stream(device):
        return None
    return curr_stream


@contextlib.contextmanager
def cudagraph_capture_stream(
    device: torch.device,
) -> Iterator[torch.cuda.Stream | None]:
    """切换至设备专属非默认录制流，使 warmup 与 capture 共享同一条流与 cuBLAS
    workspace。

    - 进入时录制流等待原当前流，确保权重与物理池初始化可见；
    - warmup 阶段在录制流上提前于默认显存池建好 cuBLAS workspace，capture 阶段透传同一
      条流给 torch.cuda.graph，避免 workspace 污染 graph pool 或虚高录制显存增量；
    - 退出时原当前流等待录制流；非 CUDA 设备（如 CPU 单测）为无操作上下文。
    """
    if device.type != "cuda":
        yield None
        return
    prev_stream = torch.cuda.current_stream(device)
    device_index = prev_stream.device_index
    if device_index not in _CAPTURE_STREAMS_BY_DEVICE:
        _CAPTURE_STREAMS_BY_DEVICE[device_index] = torch.cuda.Stream(device=device)
    stream = _CAPTURE_STREAMS_BY_DEVICE[device_index]
    if prev_stream != stream:
        stream.wait_stream(prev_stream)
    with torch.cuda.stream(stream):
        yield stream
    if prev_stream != stream:
        prev_stream.wait_stream(stream)


@dataclass(frozen=True)
class PiecewiseCaptureProfile:
    """Piecewise 分段 CUDA Graph 录制阶段的专属元数据画像（不含任何张量）。

    captured_token_sizes: 已录制的 Piecewise cudagraph token size（升序）
    num_segments:         每个 Piecewise 桶的分段图数量（L + 1）
    workspace_bytes:      Piecewise 静态段间工作区预分配字节数（bytes）
    """

    captured_token_sizes: tuple[int, ...] = ()
    num_segments: int = 0
    workspace_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "captured_token_sizes": list(self.captured_token_sizes),
            "num_segments": self.num_segments,
            "workspace_bytes": self.workspace_bytes,
        }


@dataclass(frozen=True)
class CudaGraphCaptureProfile:
    """CUDA Graph 录制阶段的耗时与显存占用纯元数据画像（不含任何张量，可安全跨层传递）。

    cudagraph_mode:          本次录制的 cudagraph mode
                             （full-decode / piecewise / full-and-piecewise）
    captured_batch_sizes:    已录制的 Full Decode cudagraph batch size（升序；仅
                             piecewise 时为空）
    capture_ms:              全部桶纯录制阶段的总耗时（ms，不含预热）
    capture_allocated_bytes: 录制阶段的 CUDA 已分配显存增量（bytes）
    capture_reserved_bytes:  录制阶段的 CUDA 已预留显存增量（bytes）
    static_buffer_bytes:     InputBatch 预分配的设备静态输入缓冲区字节数（bytes）
    piecewise:               Piecewise 分段图专属画像（未启用 piecewise 时为 None）
    """

    cudagraph_mode: CudaGraphMode = CudaGraphMode.FULL_DECODE
    captured_batch_sizes: tuple[int, ...] = ()
    capture_ms: float = 0.0
    capture_allocated_bytes: int = 0
    capture_reserved_bytes: int = 0
    static_buffer_bytes: int = 0
    piecewise: PiecewiseCaptureProfile | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "cudagraph_mode": CudaGraphMode.from_str(self.cudagraph_mode).value,
            "captured_batch_sizes": list(self.captured_batch_sizes),
            "capture_ms": self.capture_ms,
            "capture_allocated_bytes": self.capture_allocated_bytes,
            "capture_reserved_bytes": self.capture_reserved_bytes,
            "static_buffer_bytes": self.static_buffer_bytes,
        }
        if self.piecewise is not None:
            data["piecewise"] = self.piecewise.to_dict()
        return data


class _CudaArrayView:
    """供 torch.as_tensor 构造无分配器所有权（non-owning）GPU 张量的
    __cuda_array_interface__ 桥接壳。

    仅保存整数裸地址与字节数，不持有原 Tensor 引用，使原 StorageImpl 可独立归零并释放回
    graph pool。
    """

    __slots__ = ("__cuda_array_interface__",)

    def __init__(self, data_ptr: int, size_bytes: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (size_bytes,),
            "typestr": "|u1",
            "data": (data_ptr, False),
            "version": 3,
        }


def weak_ref_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """构造与 tensor 同地址但不持有其 StorageImpl 引用计数的弱引用视图。

    通过 __cuda_array_interface__ 以 |u1 原始字节流包装裸指针再 view 回目标 dtype /
    shape，纯 Python + PyTorch
    原生覆盖 bfloat16 等全部精度。原 tensor 销毁后显存块立即归还 CUDA Graph 私有池空闲表供
    后续图重叠复用；
    调用方须保证所属 graph pool 存活且在下一次任意图重放前消费完该视图。

    tensor:  [...,], 任意 dtype, cuda, contiguous
    Returns: [...,], 同 dtype / device / data_ptr(), contiguous（不计入
    CUDACachingAllocator 活跃引用）
    """
    if not tensor.is_cuda:
        raise ValueError("weak_ref_tensor 仅支持 CUDA Tensor")
    if not tensor.is_contiguous():
        raise ValueError("weak_ref_tensor 要求输入 Tensor 内存连续")
    size_bytes = tensor.numel() * tensor.element_size()
    raw_bytes = torch.as_tensor(
        _CudaArrayView(tensor.data_ptr(), size_bytes), device=tensor.device
    )
    return raw_bytes.view(tensor.dtype).view(tensor.shape)


class CudaGraphWrapper:
    """按 padded decode 批大小录制并重放整步前向的 CUDA Graph 集合（共享 graph pool）。

    不持有 runnable：仅在 capture 时传入，避免「Runner -> wrapper -> Runner 绑定方法」引用
    环拖延
    physical block pool 与 graph pool 的释放（否则须等循环 GC 才回收，虚高后续运行的峰值显
    存）。
    """

    def __init__(self, pool: tuple[int, int] | None = None) -> None:
        self._pool = torch.cuda.graph_pool_handle() if pool is None else pool
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._outputs: dict[int, torch.Tensor] = {}

    @staticmethod
    def warmup(
        runnable: Callable[[FullCaptureInputs], torch.Tensor],
        inputs: FullCaptureInputs,
    ) -> None:
        """在录制前对指定 inputs 执行 eager 预热（触发 Triton JIT 编译与 cuBLAS workspace
        初始化）。"""
        for _ in range(_NUM_CUDAGRAPH_WARMUPS):
            runnable(inputs)

    def capture(
        self,
        runnable: Callable[[FullCaptureInputs], torch.Tensor],
        inputs: FullCaptureInputs,
    ) -> None:
        """在共享 graph pool 内录制 runnable(inputs)（调用方须先完成预热，并按 batch size
        降序、不重复地调用）。

        runnable: FullCaptureInputs -> [num_seqs, hidden_size] 隐藏状态（model_dtype）；
                  inputs 须为 full padded decode 布局，图键为 inputs.input_ids.shape[0]。
        """
        batch_size = inputs.input_ids.shape[0]
        capture_stream = _active_non_default_stream(inputs.input_ids.device)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool, stream=capture_stream):
            # 脱钩原输出张量的 StorageImpl 引用计数，使其显存块在退出录制前归还 self._pool
            # 供后续小图复用。
            output = weak_ref_tensor(runnable(inputs))
        self._graphs[batch_size] = graph
        self._outputs[batch_size] = output

    def replay(self, batch_size: int) -> torch.Tensor:
        """重放与 batch_size 对应的图，返回图内静态骨干输出（下一次重放前有效）。

        Returns: [batch_size, hidden_size], model_dtype, contiguous（含右侧伪序列行）
        """
        self._graphs[batch_size].replay()
        return self._outputs[batch_size]


class _PiecewiseWorkspace:
    """Piecewise CUDA Graph 段间传递用的独立静态工作区（驻留于 graph pool 之外）。

    所有张量均为固定基址 contiguous 缓冲，全零初始化保证录制与运行期右侧补齐行恒为有限值，
    按数据流向分为三组：
    - 图内跨段常驻（不送入 AttentionBackend）：
      hidden_states: [max_tokens, hidden_size],            model_dtype, contiguous
      cosine / sine: [max_tokens, head_dim],               model_dtype, contiguous
    - 图内 pre_attention -> AttentionBackend 输入：
      query:         [max_tokens, num_heads, head_dim],    model_dtype, contiguous
      key / value:   [max_tokens, num_kv_heads, head_dim], model_dtype, contiguous
    - AttentionBackend 输出 -> 图内 post_attention：
      attn_output:   [max_tokens, num_heads * head_dim],   model_dtype, contiguous
    """

    def __init__(
        self,
        max_tokens: int,
        *,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.max_tokens = max_tokens
        # 图内跨段常驻（不经过 AttentionBackend）
        self.hidden_states = torch.zeros(
            (max_tokens, hidden_size), dtype=dtype, device=device
        )
        self.cosine = torch.zeros((max_tokens, head_dim), dtype=dtype, device=device)
        self.sine = torch.zeros((max_tokens, head_dim), dtype=dtype, device=device)
        # 图内 pre_attention 写出 -> 图外 AttentionBackend 读取
        self.query = torch.zeros(
            (max_tokens, num_heads, head_dim), dtype=dtype, device=device
        )
        self.key = torch.zeros(
            (max_tokens, num_kv_heads, head_dim), dtype=dtype, device=device
        )
        self.value = torch.zeros(
            (max_tokens, num_kv_heads, head_dim), dtype=dtype, device=device
        )
        # 图外 AttentionBackend 就地写出 -> 图内 post_attention 读取
        self.attn_output = torch.zeros(
            (max_tokens, num_heads * head_dim), dtype=dtype, device=device
        )

    @property
    def size_bytes(self) -> int:
        """工作区 7 个静态缓冲的总显存字节数。"""
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (
                self.hidden_states,
                self.cosine,
                self.sine,
                self.query,
                self.key,
                self.value,
                self.attn_output,
            )
        )


def _run_piecewise_segment_0(
    backbone: Any,
    inputs: PiecewiseCaptureInputs,
    workspace: _PiecewiseWorkspace,
) -> None:
    """Segment 0：embed_tokens + rotary_emb + layer[0].pre_attention -> 写入工作区。"""
    num_tokens = inputs.input_ids.shape[0]
    hidden = backbone.embed_tokens(inputs.input_ids)
    cosine, sine = backbone.rotary_emb(inputs.position_ids, hidden.dtype)
    query, key, value = backbone.layers[0].pre_attention(hidden, cosine, sine)
    workspace.hidden_states[:num_tokens].copy_(hidden)
    workspace.cosine[:num_tokens].copy_(cosine)
    workspace.sine[:num_tokens].copy_(sine)
    workspace.query[:num_tokens].copy_(query)
    workspace.key[:num_tokens].copy_(key)
    workspace.value[:num_tokens].copy_(value)


def _run_piecewise_middle_segment(
    backbone: Any,
    layer_idx: int,
    workspace: _PiecewiseWorkspace,
    num_tokens: int,
) -> None:
    """Segment layer_idx + 1：layer[layer_idx].post_attention + layer[layer_idx +
    1].pre_attention。"""
    hidden = backbone.layers[layer_idx].post_attention(
        workspace.hidden_states[:num_tokens],
        workspace.attn_output[:num_tokens],
    )
    query, key, value = backbone.layers[layer_idx + 1].pre_attention(
        hidden,
        workspace.cosine[:num_tokens],
        workspace.sine[:num_tokens],
    )
    workspace.hidden_states[:num_tokens].copy_(hidden)
    workspace.query[:num_tokens].copy_(query)
    workspace.key[:num_tokens].copy_(key)
    workspace.value[:num_tokens].copy_(value)


def _run_piecewise_final_segment(
    backbone: Any,
    workspace: _PiecewiseWorkspace,
    num_tokens: int,
) -> None:
    """Segment L：layer[L - 1].post_attention + norm -> 写入 workspace.hidden_states。"""
    hidden = backbone.layers[-1].post_attention(
        workspace.hidden_states[:num_tokens],
        workspace.attn_output[:num_tokens],
    )
    hidden = backbone.norm(hidden)
    workspace.hidden_states[:num_tokens].copy_(hidden)


class PiecewiseCudaGraphWrapper:
    """按 cudagraph token size 分段录制并重放非 Attention 骨干算子的 Piecewise CUDA Graph
    集合。

    每桶持有 L + 1 段独立 CUDAGraph（共享外部 graph pool），段间经 _PiecewiseWorkspace
    传递状态，层间在图外仅对真实前缀 [:num_actual_tokens] 调用 AttentionBackend.forward
    (..., out=...)。不持有 model / PagedRunner 引用，确保零引用环。
    """

    def __init__(
        self,
        max_tokens: int,
        *,
        num_layers: int,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        layer_scalings: Sequence[float],
        dtype: torch.dtype,
        device: torch.device,
        pool: tuple[int, int] | None = None,
    ) -> None:
        if num_layers < 1:
            raise ValueError("num_layers 必须大于 0")
        if len(layer_scalings) != num_layers:
            raise ValueError(
                f"layer_scalings 长度 ({len(layer_scalings)}) 必须等于 num_layers ({num_layers})"
            )
        self._pool = torch.cuda.graph_pool_handle() if pool is None else pool
        self._num_layers = num_layers
        self._layer_scalings: tuple[float, ...] = tuple(layer_scalings)
        self._workspace = _PiecewiseWorkspace(
            max_tokens,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
        )
        self._segments_by_num_tokens: dict[int, tuple[torch.cuda.CUDAGraph, ...]] = {}

    @property
    def num_segments(self) -> int:
        """每个桶的分段图总数（L + 1）。"""
        return self._num_layers + 1

    @property
    def workspace_bytes(self) -> int:
        """静态段间工作区的显存字节数。"""
        return self._workspace.size_bytes

    def warmup(self, model: torch.nn.Module, inputs: PiecewiseCaptureInputs) -> None:
        """在录制前对指定 cudagraph token size 预热全部 L + 1 段非 Attention 算子。"""
        backbone = model.model  # type: ignore[attr-defined]
        num_tokens = inputs.input_ids.shape[0]
        ws = self._workspace
        for _ in range(_NUM_CUDAGRAPH_WARMUPS):
            _run_piecewise_segment_0(backbone, inputs, ws)
            for layer_idx in range(self._num_layers - 1):
                _run_piecewise_middle_segment(backbone, layer_idx, ws, num_tokens)
            _run_piecewise_final_segment(backbone, ws, num_tokens)

    def capture(self, model: torch.nn.Module, inputs: PiecewiseCaptureInputs) -> None:
        """在共享 graph pool 内录制指定 cudagraph token size 的 L + 1 段非 Attention 图。

        调用方须先完成预热，并按 num_tokens 降序不重复调用；每段函数返回 None 使图内临时
        激活在退出捕获上下文前即时归还 graph pool。
        """
        backbone = model.model  # type: ignore[attr-defined]
        num_tokens = inputs.input_ids.shape[0]
        ws = self._workspace
        capture_stream = _active_non_default_stream(inputs.input_ids.device)
        torch.cuda.synchronize()
        segments: list[torch.cuda.CUDAGraph] = []

        seg0 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(seg0, pool=self._pool, stream=capture_stream):
            _run_piecewise_segment_0(backbone, inputs, ws)
        segments.append(seg0)

        for layer_idx in range(self._num_layers - 1):
            mid_seg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(mid_seg, pool=self._pool, stream=capture_stream):
                _run_piecewise_middle_segment(backbone, layer_idx, ws, num_tokens)
            segments.append(mid_seg)

        final_seg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(final_seg, pool=self._pool, stream=capture_stream):
            _run_piecewise_final_segment(backbone, ws, num_tokens)
        segments.append(final_seg)

        self._segments_by_num_tokens[num_tokens] = tuple(segments)

    def replay(
        self,
        num_padded_tokens: int,
        attn_metadata: AttentionMetadata,
        attn_backend: AttentionBackend,
        kv_pools: Sequence[PagedKVPool],
    ) -> torch.Tensor:
        """交替重放 L + 1 段非 Attention 图与 L 次紧凑 Attention，返回真实前缀隐藏状态。

        Returns: [num_actual_tokens, hidden_size], model_dtype, contiguous（工作区视图，
                 须在下一次重放前消费）
        """
        segments = self._segments_by_num_tokens[num_padded_tokens]
        ws = self._workspace
        num_actual_tokens = attn_metadata.slot_mapping.shape[0]
        # 零拷贝切出真实 Token 前缀视图，全程复用静态工作区，零 Padding Attention 计算。
        q_view = ws.query[:num_actual_tokens]
        k_view = ws.key[:num_actual_tokens]
        v_view = ws.value[:num_actual_tokens]
        attn_out_view = ws.attn_output[:num_actual_tokens]

        segments[0].replay()
        for layer_idx in range(self._num_layers):
            attn_backend.forward(
                q_view,
                k_view,
                v_view,
                kv_pools[layer_idx],
                attn_metadata,
                self._layer_scalings[layer_idx],
                out=attn_out_view,
            )
            segments[layer_idx + 1].replay()
        return ws.hidden_states[:num_actual_tokens]


__all__ = [
    "CudaGraphCaptureProfile",
    "CudaGraphWrapper",
    "PiecewiseCaptureProfile",
    "PiecewiseCudaGraphWrapper",
    "cudagraph_capture_stream",
    "weak_ref_tensor",
]
