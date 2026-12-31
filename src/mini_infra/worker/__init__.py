"""GPU data plane 执行与物理显存池域（Worker）：主干承载 Worker、ModelRunner、持久化
InputBatch、physical block pool、CUDA Graph（Full Decode / Piecewise）与设备端采样。"""

from mini_infra.worker.cuda_graph import (
    CudaGraphCaptureProfile,
    CudaGraphWrapper,
    PiecewiseCaptureProfile,
    PiecewiseCudaGraphWrapper,
    cudagraph_capture_stream,
)
from mini_infra.worker.cudagraph_dispatcher import (
    CudaGraphDispatcher,
    compute_cudagraph_batch_sizes,
)
from mini_infra.worker.draft_proposer import (
    DraftModelProposer,
    DraftProposalOutput,
)
from mini_infra.worker.input_batch import (
    BlockTableUpdate,
    FullCaptureInputs,
    InputBatch,
    ModelInputs,
    PiecewiseCaptureInputs,
    SeqInput,
)
from mini_infra.worker.kv_connector import (
    TRANSFER_BACKEND_KINDS,
    BatchCopyBackend,
    CpuGpuOffloadingHandler,
    CpuOnlyOffloadingHandler,
    CpuPinnedBlockCache,
    CuMemcpyBatchCopyBackend,
    KVConnectorWorker,
    OffloadingConnectorWorker,
    OffloadingHandler,
    TorchSliceCopyBackend,
    TransferBackendKind,
    TritonBatchCopyBackend,
    available_batch_copy_backends,
    coalesce_block_pairs,
    create_batch_copy_backend,
    create_offloading_handler,
)
from mini_infra.worker.model_runner import (
    ModelRunner,
    ModelRunnerOutput,
)
from mini_infra.worker.paged_block_cache import PagedBlockCache, PagedBlockPoolSpec
from mini_infra.worker.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    RejectionSampleOutput,
    extract_sampled_token_ids,
    greedy_rejection_sample,
    longest_matching_prefix,
    verify_flat_target_tokens,
)
from mini_infra.worker.resource_pool import (
    WorkerResourcePool,
    bind_resource_pool,
    ensure_resource_pool,
    get_active_resource_pool,
    open_resource_pool,
)
from mini_infra.worker.sampler import greedy_sample
from mini_infra.worker.worker import KVCachePoolSpecs, Worker

__all__ = [
    "BatchCopyBackend",
    "BlockTableUpdate",
    "CpuGpuOffloadingHandler",
    "CpuOnlyOffloadingHandler",
    "CpuPinnedBlockCache",
    "CuMemcpyBatchCopyBackend",
    "CudaGraphCaptureProfile",
    "CudaGraphDispatcher",
    "CudaGraphWrapper",
    "DraftModelProposer",
    "DraftProposalOutput",
    "FullCaptureInputs",
    "InputBatch",
    "KVCachePoolSpecs",
    "KVConnectorWorker",
    "ModelInputs",
    "ModelRunner",
    "ModelRunnerOutput",
    "OffloadingConnectorWorker",
    "OffloadingHandler",
    "PLACEHOLDER_TOKEN_ID",
    "PagedBlockCache",
    "PagedBlockPoolSpec",
    "PiecewiseCaptureInputs",
    "PiecewiseCaptureProfile",
    "PiecewiseCudaGraphWrapper",
    "RejectionSampleOutput",
    "SeqInput",
    "TRANSFER_BACKEND_KINDS",
    "TorchSliceCopyBackend",
    "TransferBackendKind",
    "TritonBatchCopyBackend",
    "Worker",
    "WorkerResourcePool",
    "available_batch_copy_backends",
    "bind_resource_pool",
    "coalesce_block_pairs",
    "compute_cudagraph_batch_sizes",
    "create_batch_copy_backend",
    "create_offloading_handler",
    "cudagraph_capture_stream",
    "ensure_resource_pool",
    "extract_sampled_token_ids",
    "get_active_resource_pool",
    "greedy_rejection_sample",
    "greedy_sample",
    "longest_matching_prefix",
    "open_resource_pool",
    "verify_flat_target_tokens",
]
