"""整步 Decode 骨干 CUDA Graph 录制与重放（归属 ④ worker data plane）。

设计取舍：
- 分桶录制：按 cudagraph batch size（[1, 2, 4] + 8 的倍数 + max_num_reqs）各录一张图，运行
  期单 Token
  步由 InputBatch 补齐（padded decode）至最近的 cudagraph batch size 后重放骨干前向，图外
  再按真实
  logits_indices 计算 lm_head 并采样；Prefill / MIXED 步保持 eager；
- 整图（FULL）而非分段（PIECEWISE）：Decode 步 Attention 也纳入图内，配对 builder.build()
  仅依赖静态形状与
  设备端张量，故 eager / flash 两种 attention backend 均可直接录制；
- 共享显存池 + 降序录制 + weak_ref_tensor：所有图共用一个 graph pool，最大 batch size 先
  录，图输出
  hidden_states 经 weak_ref_tensor 脱钩 StorageImpl 引用计数后立即归还池内空闲表，使较小的
  图同时复用
  中间激活与输出显存；
- 录制前 eager 预热：触发 Triton JIT 编译与 cuBLAS 句柄 / workspace 初始化，避免其混入录制
  区间；
- 静态地址契约：图读取 InputBatch 静态 GPU buffer 切片、读写 physical block pool，输出
  hidden_states 为
  图池弱引用视图，重放后须在下一次重放前消费（图外仅对真实待采样行执行 compute_logits 与采
  样）。
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from mini_infra.worker.input_batch import ModelInputs

# 默认批大小上限：更大的 uniform decode 批次回落 eager（控制录制耗时与图显存）。
_MAX_CUDAGRAPH_BATCH_SIZE = 512
# 每个 cudagraph batch size 录制前的 eager 预热次数。
_NUM_CUDAGRAPH_WARMUPS = 1


@dataclass(frozen=True)
class CudaGraphCaptureProfile:
    """CUDA Graph 录制阶段的耗时与显存占用纯元数据画像（不含任何张量，可安全跨层传递）。

    captured_batch_sizes:    已录制的 cudagraph batch size（升序）
    capture_ms:              全部 cudagraph batch size 纯录制阶段的总耗时（ms，不含预热）
    capture_allocated_bytes: 录制阶段的 CUDA 已分配显存增量（bytes）
    capture_reserved_bytes:  录制阶段的 CUDA 已预留显存增量（bytes）
    static_buffer_bytes:     InputBatch 预分配的设备静态输入缓冲区字节数（bytes）
    """

    captured_batch_sizes: tuple[int, ...] = ()
    capture_ms: float = 0.0
    capture_allocated_bytes: int = 0
    capture_reserved_bytes: int = 0
    static_buffer_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "captured_batch_sizes": list(self.captured_batch_sizes),
            "capture_ms": self.capture_ms,
            "capture_allocated_bytes": self.capture_allocated_bytes,
            "capture_reserved_bytes": self.capture_reserved_bytes,
            "static_buffer_bytes": self.static_buffer_bytes,
        }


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

    def __init__(self) -> None:
        self._pool = torch.cuda.graph_pool_handle()
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._outputs: dict[int, torch.Tensor] = {}

    @staticmethod
    def warmup(
        runnable: Callable[[ModelInputs], torch.Tensor],
        inputs: ModelInputs,
    ) -> None:
        """在录制前对指定 inputs 执行 eager 预热（触发 Triton JIT 编译与 cuBLAS workspace
        初始化）。"""
        for _ in range(_NUM_CUDAGRAPH_WARMUPS):
            runnable(inputs)

    def capture(
        self,
        runnable: Callable[[ModelInputs], torch.Tensor],
        inputs: ModelInputs,
    ) -> None:
        """在共享 graph pool 内录制 runnable(inputs)（调用方须先完成预热，并按 batch size
        降序、不重复地调用）。

        runnable: ModelInputs -> [num_seqs, hidden_size] 隐藏状态（model_dtype）；inputs
        须为 is_cudagraph_batch 布局，
                  图键为 inputs.input_ids.shape[0]。
        """
        batch_size = inputs.input_ids.shape[0]
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool):
            # 脱钩原输出张量的 StorageImpl 引用计数，使其显存块在退出录制前归还 self._pool
            # 供后续小图复用。
            output = weak_ref_tensor(runnable(inputs))
        self._graphs[batch_size] = graph
        self._outputs[batch_size] = output

    def __call__(self, inputs: ModelInputs) -> torch.Tensor:
        """重放与 inputs 批大小对应的图，返回图内静态骨干输出（下一次重放前有效）。

        Returns: [batch_size, hidden_size], model_dtype, contiguous（含右侧伪序列行）
        """
        batch_size = inputs.input_ids.shape[0]
        self._graphs[batch_size].replay()
        return self._outputs[batch_size]


__all__ = [
    "CudaGraphCaptureProfile",
    "CudaGraphWrapper",
    "compute_cudagraph_batch_sizes",
    "weak_ref_tensor",
]
