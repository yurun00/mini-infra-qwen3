"""GPU data plane 执行与物理显存池域（Worker）：主干承载 PagedRunner、持久化 InputBatch、
physical block pool、CUDA Graph（Full Decode / Piecewise）与设备端采样。"""

from mini_infra.worker.base_runner import BaseModelRunner
from mini_infra.worker.cuda_graph import (
    CudaGraphCaptureProfile,
    CudaGraphWrapper,
    PiecewiseCaptureProfile,
    PiecewiseCudaGraphWrapper,
    cudagraph_capture_stream,
)
from mini_infra.worker.cudagraph_dispatcher import (
    CUDA_GRAPH_MODES,
    CudaGraphDispatch,
    CudaGraphDispatcher,
    CudaGraphMode,
    compute_cudagraph_batch_sizes,
    has_full_decode_cudagraph,
    has_piecewise_cudagraph,
    parse_cudagraph_mode,
)
from mini_infra.worker.input_batch import (
    InputBatch,
    ModelInputs,
    SeqInput,
)
from mini_infra.worker.paged_block_cache import PagedBlockCache, PagedBlockPoolSpec
from mini_infra.worker.paged_runner import (
    PagedRunner,
    PagedStepOutput,
)
from mini_infra.worker.sampler import greedy_sample

__all__ = [
    "CUDA_GRAPH_MODES",
    "BaseModelRunner",
    "CudaGraphCaptureProfile",
    "CudaGraphDispatch",
    "CudaGraphDispatcher",
    "CudaGraphMode",
    "CudaGraphWrapper",
    "InputBatch",
    "ModelInputs",
    "PagedBlockCache",
    "PagedBlockPoolSpec",
    "PagedRunner",
    "PagedStepOutput",
    "PiecewiseCaptureProfile",
    "PiecewiseCudaGraphWrapper",
    "SeqInput",
    "compute_cudagraph_batch_sizes",
    "cudagraph_capture_stream",
    "greedy_sample",
    "has_full_decode_cudagraph",
    "has_piecewise_cudagraph",
    "parse_cudagraph_mode",
]
