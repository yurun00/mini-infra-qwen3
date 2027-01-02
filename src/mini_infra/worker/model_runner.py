"""Paged KV Cache 专职执行器：持有持久化 InputBatch 与 physical block pool，驱动静态缓冲前
向执行。

核心职责与边界：
- 内部私有持有 physical block pool（PagedBlockCache）与有状态 InputBatch（预分配 CPU
  pinned memory +
  固定地址 GPU 静态 buffer），彻底消除每步动态构造 GPU Tensor 与全量重传 block_tables；
- 只认整数物理索引（batch_slot_idx / physical_block_id）与裸张量，仅消费 Scheduler 下发的
  增量 diff
  （new_blocks_by_batch_slot / retired_batch_slots），不感知 request_idx 或请求状态机；
- 所有单步输入张量恒定切片自固定基址的静态 GPU 缓冲；启用 cuda graph 时由 capture_model()
  按 cudagraph batch size
  录制整步 Decode 骨干前向（不含 lm_head），execute_model 对 padded decode 步重放图、图外
  按需执行
  compute_logits 并采样，其余步 eager 执行。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from typing import NamedTuple

import torch

from mini_infra.config import (
    AttentionBackendKind,
    CudaGraphMode,
)
from mini_infra.device import StagedStepTimer, resolve_device, synchronize
from mini_infra.kv_transfer import KVConnectorOutput
from mini_infra.model.attention import (
    AttentionBackend,
    AttentionMetadata,
    AttentionMetadataBuilder,
    get_attn_backend,
)
from mini_infra.model.attention.flash import FlashAttentionMetadata
from mini_infra.model.config import ModelConfig
from mini_infra.worker.cuda_graph import (
    CudaGraphCaptureProfile,
    CudaGraphWrapper,
    PiecewiseCaptureProfile,
    PiecewiseCudaGraphWrapper,
    cudagraph_capture_stream,
)
from mini_infra.worker.cudagraph_dispatcher import CudaGraphDispatcher
from mini_infra.worker.input_batch import (
    BlockTableUpdate,
    FullCaptureInputs,
    InputBatch,
    ModelInputs,
    SeqInput,
)
from mini_infra.worker.paged_block_cache import PagedBlockCache, PagedBlockPoolSpec
from mini_infra.worker.rejection_sampler import (
    extract_sampled_token_ids,
    verify_flat_target_tokens,
)
from mini_infra.worker.resource_pool import (
    WorkerResourcePool,
    get_active_resource_pool,
)
from mini_infra.worker.sampler import greedy_sample


class ModelRunnerOutput(NamedTuple):
    """单步 Paged 执行的产出（Prefill / Chunked Prefill / Decode / Verify 混批共用）。

    next_tokens:             按 logits_indices 次序采样的下一个 Token ID 列表（启用块
                             验证时为各序列新采样有效 Token 的展平列表）
    model_ms:                模型前向 + 就地写池 + 采样（及可选设备端验证）设备耗时（ms）
    prepare_ms:              InputBatch 增量更新 + 异步 H2D 耗时（ms）
    host_submit_ms:          模型前向 + 采样的 CPU 侧提交耗时（ms，CUDA 下不含末尾
                             synchronize 等待时间）
    captured_logits:         [num_sampled, vocab_size], float32, cpu, contiguous（未启用
                             采集时为 None）
    sampled_token_ids:       启用 Speculative Verify 时按待采样序列给出的新采样 Token 元组
                             （不含上轮末位，每项长度恒为 num_accepted + 1，含已接受草稿
                             + Correction / Bonus）；未启用时为 None
    executed_cudagraph_mode: 本步实际命中的 CUDA Graph 执行路径（NONE / FULL_DECODE /
                             PIECEWISE，由 CudaGraphDispatcher 在 CPU 侧 O(1) 决定）
    cudagraph_bucket_tokens: 本步命中 CUDA Graph 时的图桶尺寸（Token 数，NONE 时为 0）
    decode_num_splits:       FlashAttention Paged Decode 通路使用的 Split-KV 分片数
                             （非 Flash backend 或本步无 Decode 序列时为 0，单 pass
                             为 1，触发 Split-KV 为 >= 2）
    kv_connector_output:     可选 KV Connector 数据面本步回报的完成事件与旁路统计
                             （由 Worker.execute_model 闭环附着，未启用时为 None）
    """

    next_tokens: list[int]
    model_ms: float
    prepare_ms: float
    host_submit_ms: float = 0.0
    captured_logits: torch.Tensor | None = None
    sampled_token_ids: tuple[tuple[int, ...], ...] | None = None
    executed_cudagraph_mode: CudaGraphMode = CudaGraphMode.NONE
    cudagraph_bucket_tokens: int = 0
    decode_num_splits: int = 0
    kv_connector_output: KVConnectorOutput | None = None


class ModelRunner:
    """单模型专职执行器：持有单个模型、physical block pool 与持久化 InputBatch，驱动任意
    变长混批前向。

    - 接收 ModelConfig 与 device 构造，经 self._resource_pool（自动复用当前活跃作用域内
      的 WorkerResourcePool，否则创建私有池）完成权重加载（构造即完备，无未加载中间态）；
    - 有状态 InputBatch 由 initialize_input_batch(max_blocks_per_req) 预分配并持有，
      physical block pool（PagedBlockCache）由 initialize_kv_cache(num_blocks) 独立分配并
      持有，两者职责正交，运行期零输入张量动态分配；
    - 单一入口 execute_model(seq_inputs, ...) 消费增量 diff，统一承接 Prefill、Chunked
      Prefill、Decode、Verify 及混批；
    - cudagraph_mode 非 NONE 时由 initialize_input_batch 构造 CudaGraphDispatcher，统一
      维护 Full Decode 的 batch_sizes 与 Piecewise 的 token_sizes 并产出录制计划与单步分
      派；capture_model() 须在 initialize_kv_cache 之后、首次 execute_model 之前调用（图
      内固化静态缓冲与 physical block pool 地址）。
    """

    def __init__(
        self,
        model_config: ModelConfig,
        device: torch.device | str,
        block_size: int,
        pad_token_id: int = 0,
        attention_backend: AttentionBackendKind = "eager",
        *,
        cudagraph_mode: CudaGraphMode | str = CudaGraphMode.NONE,
    ):
        resolved_device = resolve_device(device)
        resolved_mode = CudaGraphMode.from_str(cudagraph_mode)
        if resolved_mode is not CudaGraphMode.NONE and resolved_device.type != "cuda":
            raise ValueError(f"cuda graph 仅支持 CUDA 设备，实际为 {resolved_device}")

        self.model_config: ModelConfig = model_config
        self.device = resolved_device
        self.block_size = block_size
        self.pad_token_id = pad_token_id
        self.cudagraph_mode: CudaGraphMode = resolved_mode
        self.attn_backend: AttentionBackend = get_attn_backend(attention_backend)
        active_pool = get_active_resource_pool()
        self._is_resource_pool_owned = active_pool is None
        self._resource_pool: WorkerResourcePool = (
            active_pool if active_pool is not None else WorkerResourcePool()
        )
        self._block_cache: PagedBlockCache | None = None
        self._input_batch: InputBatch | None = None
        self._cudagraph_dispatcher: CudaGraphDispatcher | None = None
        self._full_cudagraph_wrapper: CudaGraphWrapper | None = None
        self._full_decode_num_splits_by_batch_size: dict[int, int] = {}
        self._piecewise_cudagraph_wrapper: PiecewiseCudaGraphWrapper | None = None
        self._step_timer = StagedStepTimer(self.device)
        # 独立输出 D2H 流：隔离步尾采样 Token / Logits 回传与 compute_stream，防止
        # compute_stream 上次活跃引擎粘滞到 D2H Copy Engine 而拖慢下一步定时事件与小 H2D。
        self._output_copy_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        )

        loaded_model = self._resource_pool.acquire_model(model_config, self.device)
        param = next(loaded_model.parameters())
        self._model: torch.nn.Module | None = loaded_model
        self._dtype: torch.dtype | None = param.dtype
        self._attn_metadata_builder: AttentionMetadataBuilder | None = (
            self.attn_backend.get_builder_cls()(
                self.block_size,
                param.dtype,
                self.model_config.arch_config.num_key_value_heads,
            )
        )

    @property
    def model(self) -> torch.nn.Module:
        """返回已加载的模型（close() 后访问报错）。"""
        if self._model is None:
            raise RuntimeError("ModelRunner 已关闭，无法访问 model")
        return self._model

    @property
    def dtype(self) -> torch.dtype:
        """返回已加载模型的权重精度（close() 后访问报错）。"""
        if self._dtype is None:
            raise RuntimeError("ModelRunner 已关闭，无法访问 dtype")
        return self._dtype

    @property
    def attn_metadata_builder(self) -> AttentionMetadataBuilder:
        """返回与模型精度配对的 attention metadata builder（close() 后报错）。"""
        if self._attn_metadata_builder is None:
            raise RuntimeError("ModelRunner 已关闭，无法访问 attn_metadata_builder")
        return self._attn_metadata_builder

    @property
    def input_batch(self) -> InputBatch:
        """返回已初始化的持久化 InputBatch（供内部前向、CUDA Graph 静态缓冲绑定与测试验
        证）。"""
        if self._input_batch is None:
            raise RuntimeError(
                "InputBatch 尚未初始化，请先调用 initialize_input_batch(max_blocks_per_req)"
            )
        return self._input_batch

    def _require_cudagraph_dispatcher(self) -> CudaGraphDispatcher:
        """返回已初始化的 CUDA Graph 分派与分桶查表决策器。"""
        if self._cudagraph_dispatcher is None:
            raise RuntimeError(
                "CudaGraphDispatcher 尚未初始化，请先调用 "
                "initialize_input_batch(max_blocks_per_req)"
            )
        return self._cudagraph_dispatcher

    def initialize_input_batch(
        self,
        max_blocks_per_req: int,
        *,
        max_num_reqs: int = 64,
        max_num_tokens: int,
    ) -> None:
        """预分配持久化 InputBatch（CPU pinned memory + 固定基址 GPU 静态缓冲）。

        与 initialize_kv_cache 正交分离：仅依赖并发上限、单请求最大逻辑块数与单步最大
        Token 数，
        不涉及物理 KV 池显存分配。
        """
        if max_num_reqs < 1:
            raise ValueError("max_num_reqs 必须大于 0")
        resolved_max_tokens = max(max_num_reqs, max_num_tokens)
        self._input_batch = InputBatch(
            max_num_reqs=max_num_reqs,
            max_num_tokens=resolved_max_tokens,
            max_blocks_per_req=max_blocks_per_req,
            block_size=self.block_size,
            device=self.device,
        )
        self._cudagraph_dispatcher = CudaGraphDispatcher.from_mode(
            self.cudagraph_mode,
            max_num_reqs=max_num_reqs,
            max_num_tokens=resolved_max_tokens,
        )

    def initialize_kv_cache(self, num_blocks: int) -> PagedBlockPoolSpec:
        """按上层下发的物理块数分配并持有 physical block pool，返回不含张量的纯元数据
        规格。

        物理张量生命周期归 Runner 独占，上层仅持返回的 PagedBlockPoolSpec 做显存计量。
        """
        config = self.model.config  # type: ignore[attr-defined]
        self._block_cache = PagedBlockCache(
            num_layers=config.num_hidden_layers,
            num_blocks=num_blocks,
            block_size=self.block_size,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        return self._block_cache.spec

    def _require_block_cache(self) -> PagedBlockCache:
        """返回私有持有的 physical block pool（内部前向用；外部仅限 Test-only 验证落盘
        K/V）。"""
        if self._block_cache is None:
            raise RuntimeError(
                "physical block pool 尚未初始化，请先调用 initialize_kv_cache(num_blocks)"
            )
        return self._block_cache

    def apply_block_table_updates(self, block_table_update: BlockTableUpdate) -> None:
        """按 retire -> truncate -> append 顺序更新 InputBatch 的 Host 侧 block table。"""
        self.input_batch.apply_block_table_updates(block_table_update)

    def retire_batch_slots(self, retired_batch_slots: Sequence[int]) -> None:
        """清理已完成请求的常驻 batch_slot_idx 状态。"""
        self.input_batch.retire_batch_slots(retired_batch_slots)

    def clear_batch(self) -> None:
        """清空 InputBatch 中全部活跃槽位映射（不释放静态缓冲）。"""
        self.input_batch.clear()

    def close(self) -> None:
        """确定性释放模型引用、physical block pool 与 CUDA Graph 句柄（幂等）。"""
        self._full_cudagraph_wrapper = None
        self._full_decode_num_splits_by_batch_size = {}
        self._piecewise_cudagraph_wrapper = None
        self._block_cache = None
        if self._is_resource_pool_owned:
            self._resource_pool.close()
        self._input_batch = None
        self._cudagraph_dispatcher = None
        self._model = None
        self._dtype = None
        self._attn_metadata_builder = None
        self._output_copy_stream = None

    def _run_backbone(
        self,
        inputs: ModelInputs | FullCaptureInputs,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        """构建 backend 专属 metadata 并执行单步 Paged 骨干前向（层内经 AttentionBackend
        就地写池）。

        Returns: [num_tokens, hidden_size], model_dtype, contiguous
        """
        resolved_metadata = (
            attn_metadata
            if attn_metadata is not None
            else self.attn_metadata_builder.build(inputs.raw_attn_metadata)
        )
        return self.model(
            inputs.input_ids,
            position_ids=inputs.position_ids,
            attn_metadata=resolved_metadata,
            attn_backend=self.attn_backend,
            kv_pools=self._require_block_cache().kv_pools,
        )

    def _compute_logits(
        self,
        hidden_states: torch.Tensor,
        inputs: ModelInputs,
        num_seqs: int,
    ) -> torch.Tensor:
        """在图外按需计算待采样位 Logits；满采样单 Token 步走零拷贝行切片跳过
        index_select。

        hidden_states: [num_tokens or padded_num_seqs, hidden_size], model_dtype,
        contiguous
        Returns:       [num_sampled, vocab_size], model_dtype, contiguous
        """
        logits_indices = inputs.logits_indices
        if (
            inputs.raw_attn_metadata.max_query_len == 1
            and logits_indices.shape[0] == num_seqs
        ):
            # max_query_len == 1 且每条真实序列均采样 1 位时，logits_indices 恒为
            # [0..num_seqs-1]，
            # 直接以零拷贝行切片喂给 lm_head（同时裁去 padded decode 右侧伪行，免去一次
            # index_select）。
            return self.model.compute_logits(hidden_states[:num_seqs])  # type: ignore[operator]
        return self.model.compute_logits(hidden_states, logits_indices)  # type: ignore[operator]

    @torch.inference_mode()
    def capture_model(self) -> CudaGraphCaptureProfile:
        """按 cudagraph_mode 统一降序预热并录制骨干 CUDA Graph（Full Decode 与 Piecewise
        共享单一 graph pool，不含 lm_head），返回录制耗时与显存画像。

        先完成全部桶的 eager 预热（触发 Triton JIT 编译与 cuBLAS workspace 初始化），同步
        后统一起止计量纯录制耗时与显存增量；Piecewise 静态段间工作区在录制计时前预分配并
        单独计入 piecewise.workspace_bytes。
        """
        if self.cudagraph_mode is CudaGraphMode.NONE:
            raise RuntimeError("未启用 cuda graph（cudagraph_mode='none'）")
        dispatcher = self._require_cudagraph_dispatcher()
        graph_pool = self._resource_pool.get_graph_pool(self.device)

        full_wrapper = CudaGraphWrapper(pool=graph_pool) if dispatcher.has_full else None
        piecewise_wrapper: PiecewiseCudaGraphWrapper | None = None
        if dispatcher.has_piecewise:
            config = self.model.config  # type: ignore[attr-defined]
            backbone = self.model.model  # type: ignore[attr-defined]
            piecewise_wrapper = PiecewiseCudaGraphWrapper(
                dispatcher.max_token_size,
                num_layers=config.num_hidden_layers,
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                layer_scalings=tuple(
                    layer.self_attn.scaling for layer in backbone.layers
                ),
                dtype=self.dtype,
                device=self.device,
                pool=graph_pool,
            )

        capture_plan = dispatcher.capture_plan()

        with cudagraph_capture_stream(self.device):
            for kind, size in capture_plan:
                if kind is CudaGraphMode.PIECEWISE:
                    assert piecewise_wrapper is not None
                    piecewise_wrapper.warmup(
                        self.model, self.input_batch.prepare_dummy_piecewise(size)
                    )
                else:
                    assert full_wrapper is not None
                    full_wrapper.warmup(
                        self._run_backbone,
                        self.input_batch.prepare_dummy_full_decode(size),
                    )
            synchronize(self.device)

            allocated_before = torch.cuda.memory_allocated(self.device)
            reserved_before = torch.cuda.memory_reserved(self.device)
            full_decode_num_splits_by_batch_size: dict[int, int] = {}

            def _run_full_decode_backbone(inp: FullCaptureInputs) -> torch.Tensor:
                built_meta = self.attn_metadata_builder.build(inp.raw_attn_metadata)
                if isinstance(built_meta, FlashAttentionMetadata):
                    full_decode_num_splits_by_batch_size[inp.input_ids.shape[0]] = (
                        built_meta.decode_num_splits
                    )
                return self._run_backbone(inp, attn_metadata=built_meta)

            capture_start = time.perf_counter()
            for kind, size in capture_plan:
                if kind is CudaGraphMode.PIECEWISE:
                    assert piecewise_wrapper is not None
                    piecewise_wrapper.capture(
                        self.model, self.input_batch.prepare_dummy_piecewise(size)
                    )
                else:
                    assert full_wrapper is not None
                    full_wrapper.capture(
                        _run_full_decode_backbone,
                        self.input_batch.prepare_dummy_full_decode(size),
                    )
            synchronize(self.device)
        capture_ms = (time.perf_counter() - capture_start) * 1000.0
        capture_allocated_bytes = max(
            0, torch.cuda.memory_allocated(self.device) - allocated_before
        )
        capture_reserved_bytes = max(
            0, torch.cuda.memory_reserved(self.device) - reserved_before
        )

        self._full_cudagraph_wrapper = full_wrapper
        self._full_decode_num_splits_by_batch_size = full_decode_num_splits_by_batch_size
        self._piecewise_cudagraph_wrapper = piecewise_wrapper
        return CudaGraphCaptureProfile(
            cudagraph_mode=self.cudagraph_mode,
            captured_batch_sizes=dispatcher.batch_sizes,
            capture_ms=capture_ms,
            capture_allocated_bytes=capture_allocated_bytes,
            capture_reserved_bytes=capture_reserved_bytes,
            static_buffer_bytes=self.input_batch.static_buffer_bytes,
            piecewise=(
                PiecewiseCaptureProfile(
                    captured_token_sizes=dispatcher.token_sizes,
                    num_segments=piecewise_wrapper.num_segments,
                    workspace_bytes=piecewise_wrapper.workspace_bytes,
                )
                if piecewise_wrapper is not None
                else None
            ),
        )

    def _require_full_cudagraph_wrapper(self) -> CudaGraphWrapper:
        if self._full_cudagraph_wrapper is None:
            raise RuntimeError("CUDA Graph 尚未录制，请先调用 capture_model()")
        return self._full_cudagraph_wrapper

    def _require_piecewise_cudagraph_wrapper(self) -> PiecewiseCudaGraphWrapper:
        if self._piecewise_cudagraph_wrapper is None:
            raise RuntimeError("Piecewise CUDA Graph 尚未录制，请先调用 capture_model()")
        return self._piecewise_cudagraph_wrapper

    def execute_model(
        self,
        seq_inputs: Sequence[SeqInput],
        *,
        block_table_update: BlockTableUpdate | None = None,
        draft_tokens_by_batch_slot: Mapping[int, Sequence[int]] | None = None,
        should_capture_logits: bool = False,
        on_async_work: Callable[[], None] | None = None,
    ) -> ModelRunnerOutput:
        """统一单步执行入口：消费 block table 增量 diff 组装静态缓冲输入、前向写池与图外按
        需采样（及可选设备端 Speculative Verify）。

        同一 batch 内可任意混合 Prefill（q_len > 1）、Chunked Prefill、Decode（q_len ==
        1）与 Verify（q_len = 1 + k）；仅 block_tables 按 retire -> truncate -> append
        做跨步增量同步，其余步级一维输入按 seq_inputs 原地覆写静态缓冲并异步 H2D；按
        cudagraph_mode 分派至 Full Decode 整图、Piecewise 分段图（层间紧凑 Attention）
        或 eager，随后在图外仅对真实待采样位执行 compute_logits、greedy_sample；传入
        draft_tokens_by_batch_slot（稀疏映射，仅需登记带候选的 batch_slot_idx；传空映射
        {} 同样启用验证输出格式）时，在设备端执行贪心 Rejection Sampling。
        """
        self._step_timer.start_prepare()
        step_mode, padded_num_tokens = (
            self._require_cudagraph_dispatcher().dispatch_seq_inputs(seq_inputs)
        )
        step_inputs = self.input_batch.prepare_step(
            seq_inputs,
            block_table_update=block_table_update,
            cudagraph_mode=step_mode,
            padded_num_tokens=padded_num_tokens,
        )
        draft_tokens_by_sampled_seq = (
            tuple(
                draft_tokens_by_batch_slot.get(seq.batch_slot_idx, ())
                for seq in seq_inputs
                if seq.num_sampled_tokens > 0
            )
            if draft_tokens_by_batch_slot is not None
            else None
        )
        # CUDA Graph 步前向发射仅 ~0.2-0.5 ms 且步尾同步排空 GPU，须在 replay() 发射后、
        # synchronize() 前再拼 ctypes 描述符以藏进本步 GPU 计算；Eager 步 CPU 逐算子发射
        # 本身长达数十 ms，放在 forward 前避免推迟 DMA 启动。
        # TODO(kv-offloading): 一旦将 CuMemcpyBatchCopyBackend 描述符组装循环下沉为
        # 极薄 C 扩展（8 ms -> 0.1 ms）或引入 Async Scheduling，可统一在 prepare_step()
        # 之后、forward 之前提交后台异步作业，无需按 step_mode 分流。
        should_defer_until_sync = step_mode is not CudaGraphMode.NONE
        self._step_timer.start_model(
            on_before_model=None if should_defer_until_sync else on_async_work
        )
        built_attn_metadata: AttentionMetadata | None = None
        if step_inputs.cudagraph_mode is CudaGraphMode.FULL_DECODE:
            # [padded_num_seqs, hidden_size] 图内静态骨干输出 -> 图外仅对真实待采样行计算
            # lm_head
            hidden_states = self._require_full_cudagraph_wrapper().replay(
                step_inputs.input_ids.shape[0]
            )
        elif step_inputs.cudagraph_mode is CudaGraphMode.PIECEWISE:
            built_attn_metadata = self.attn_metadata_builder.build(
                step_inputs.raw_attn_metadata
            )
            hidden_states = self._require_piecewise_cudagraph_wrapper().replay(
                step_inputs.input_ids.shape[0],
                built_attn_metadata,
                self.attn_backend,
                self._require_block_cache().kv_pools,
            )
        else:
            built_attn_metadata = self.attn_metadata_builder.build(
                step_inputs.raw_attn_metadata
            )
            hidden_states = self._run_backbone(
                step_inputs, attn_metadata=built_attn_metadata
            )
        logits = self._compute_logits(hidden_states, step_inputs, len(seq_inputs))
        next_token, sampled_logits = greedy_sample(logits)
        rejection_output = (
            verify_flat_target_tokens(next_token.squeeze(-1), draft_tokens_by_sampled_seq)
            if draft_tokens_by_sampled_seq is not None
            else None
        )
        timings = self._step_timer.finish(
            on_before_sync=on_async_work if should_defer_until_sync else None
        )
        if step_inputs.cudagraph_mode is CudaGraphMode.FULL_DECODE:
            # 直接读取录制期固化的 Split-KV 分片数（与图内实际录制的分片严格同源）
            decode_num_splits = self._full_decode_num_splits_by_batch_size.get(
                step_inputs.input_ids.shape[0], 0
            )
        elif isinstance(built_attn_metadata, FlashAttentionMetadata):
            decode_num_splits = built_attn_metadata.decode_num_splits
        else:
            decode_num_splits = 0
        # finish() 已完成 compute_stream 同步，在独立 output_copy_stream 上同步 D2H 回传，
        # 保持 compute_stream 上次活跃引擎停留在 Compute Engine。
        output_copy_ctx = (
            torch.cuda.stream(self._output_copy_stream)
            if self._output_copy_stream is not None
            else nullcontext()
        )
        with output_copy_ctx:
            captured_logits = (
                sampled_logits.to(device="cpu", dtype=torch.float32, copy=True)
                if should_capture_logits
                else None
            )
            if rejection_output is not None:
                sampled_token_ids = extract_sampled_token_ids(rejection_output)
                next_tokens = [tok for seq_toks in sampled_token_ids for tok in seq_toks]
            else:
                sampled_token_ids = None
                next_tokens = next_token.squeeze(-1).tolist()
        return ModelRunnerOutput(
            next_tokens=next_tokens,
            model_ms=timings.model_ms,
            prepare_ms=timings.prepare_ms,
            host_submit_ms=timings.host_submit_ms,
            captured_logits=captured_logits,
            sampled_token_ids=sampled_token_ids,
            executed_cudagraph_mode=step_inputs.cudagraph_mode,
            cudagraph_bucket_tokens=(
                padded_num_tokens if padded_num_tokens is not None else 0
            ),
            decode_num_splits=decode_num_splits,
        )


__all__ = [
    "BlockTableUpdate",
    "ModelInputs",
    "ModelRunner",
    "ModelRunnerOutput",
    "SeqInput",
]
