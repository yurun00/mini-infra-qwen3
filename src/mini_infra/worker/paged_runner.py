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

import time
from collections.abc import Sequence
from typing import NamedTuple

import torch

from mini_infra.device import StagedStepTimer, synchronize
from mini_infra.model.attention import (
    AttentionBackend,
    AttentionBackendKind,
    get_attn_backend,
)
from mini_infra.worker.base_runner import BaseModelRunner
from mini_infra.worker.cuda_graph import (
    CudaGraphCaptureProfile,
    CudaGraphWrapper,
    PiecewiseCaptureProfile,
    PiecewiseCudaGraphWrapper,
    cudagraph_capture_stream,
)
from mini_infra.worker.cudagraph_dispatcher import (
    CudaGraphDispatcher,
    CudaGraphMode,
)
from mini_infra.worker.input_batch import (
    InputBatch,
    ModelInputs,
    SeqInput,
)
from mini_infra.worker.paged_block_cache import PagedBlockCache, PagedBlockPoolSpec
from mini_infra.worker.sampler import greedy_sample


class PagedStepOutput(NamedTuple):
    """单步 Paged 执行的产出（Prefill / Chunked Prefill / Decode / 混批共用）。

    next_tokens:     按 logits_indices 次序采样的下一个 Token ID 列表（长度为
                     num_sampled）
    model_ms:        模型前向 + 就地写池 + 采样设备执行耗时（ms）
    prepare_ms:      InputBatch 增量更新 + 异步 H2D 耗时（ms）
    host_submit_ms:  模型前向 + 采样的 CPU 侧提交耗时（ms，CUDA 下不含末尾 synchronize 等
                     待时间）
    captured_logits: [num_sampled, vocab_size], float32, cpu, contiguous（未启用采集时为
    None）
    """

    next_tokens: list[int]
    model_ms: float
    prepare_ms: float
    host_submit_ms: float = 0.0
    captured_logits: torch.Tensor | None = None


class PagedRunner(BaseModelRunner[AttentionBackend]):
    """Paged KV Cache 场景专职执行器：持有 physical block pool 与持久化 InputBatch，驱动任
    意变长混批前向。

    - attention_backend 在构造时解析为无状态 AttentionBackend 实例，并按 block_size 与模型
      dtype
      实例化配对的 attention metadata builder；
    - 有状态 InputBatch 由 initialize_input_batch(max_blocks_per_req) 预分配并持有，
      physical block pool（PagedBlockCache）由 initialize_kv_cache(num_blocks) 独立分配并
      持有，
      两者职责正交，运行期零输入张量动态分配；
    - 单一入口 execute_model(seq_inputs, ...) 消费增量 diff，统一承接 Prefill、Chunked
      Prefill、Decode 及混批；
    - cudagraph_mode 非 "none" 时按模式配置 InputBatch 的 cudagraph_batch_sizes（Full
      Decode padded decode）与 cudagraph_token_sizes（Piecewise 分段图），capture_model()
      须在 initialize_kv_cache 之后、首次 execute_model 之前调用（图内固化静态缓冲与
      physical block pool 地址）。
    """

    def __init__(
        self,
        model: torch.nn.Module,
        block_size: int,
        pad_token_id: int = 0,
        attention_backend: AttentionBackendKind = "eager",
        *,
        cudagraph_mode: CudaGraphMode = "none",
    ):
        super().__init__(model, pad_token_id, attention_backend)
        if cudagraph_mode != "none" and self.device.type != "cuda":
            raise ValueError(f"cuda graph 仅支持 CUDA 设备，实际为 {self.device}")
        self.block_size = block_size
        self.cudagraph_mode: CudaGraphMode = cudagraph_mode
        self.attn_metadata_builder = self.attn_backend.get_builder_cls()(
            block_size, self.dtype
        )
        self._block_cache: PagedBlockCache | None = None
        self._input_batch: InputBatch | None = None
        self._cudagraph_dispatcher: CudaGraphDispatcher | None = None
        self._cudagraph_wrapper: CudaGraphWrapper | None = None
        self._piecewise_cudagraph_wrapper: PiecewiseCudaGraphWrapper | None = None
        self._step_timer = StagedStepTimer(self.device)

    def _resolve_attn_backend(self, kind: AttentionBackendKind) -> AttentionBackend:
        return get_attn_backend(kind)

    @property
    def input_batch(self) -> InputBatch:
        """返回已初始化的持久化 InputBatch（供内部前向、CUDA Graph 静态缓冲绑定与测试验
        证）。"""
        if self._input_batch is None:
            raise RuntimeError(
                "InputBatch 尚未初始化，请先调用 initialize_input_batch(max_blocks_per_req)"
            )
        return self._input_batch

    @property
    def cudagraph_dispatcher(self) -> CudaGraphDispatcher:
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
        max_num_tokens: int | None = None,
    ) -> None:
        """预分配持久化 InputBatch（CPU pinned memory + 固定基址 GPU 静态缓冲）。

        与 initialize_kv_cache 正交分离：仅依赖并发上限、单请求最大逻辑块数与单步最大
        Token 数，
        不涉及物理 KV 池显存分配。
        """
        if max_num_reqs < 1:
            raise ValueError("max_num_reqs 必须大于 0")
        resolved_max_tokens = max(
            max_num_reqs,
            max_num_tokens
            if max_num_tokens is not None
            else max_blocks_per_req * self.block_size,
        )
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
        """按上层下发的物理块数分配并持有 physical block pool，返回不含张量的纯元数据规
        格。

        物理张量生命周期归 Runner，Engine 仅持返回的 PagedBlockPoolSpec 做显存计量。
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

    def retire_batch_slots(self, retired_batch_slots: Sequence[int]) -> None:
        """清理已完成请求的常驻 batch_slot_idx 状态。"""
        self.input_batch.retire_batch_slots(retired_batch_slots)

    def clear_batch(self) -> None:
        """清空 InputBatch 中全部活跃槽位映射（不释放底层预分配静态缓冲）。"""
        self.input_batch.clear()

    def _run_backbone(self, inputs: ModelInputs) -> torch.Tensor:
        """构建 backend 专属 metadata 并执行单步 Paged 骨干前向（层内经 AttentionBackend
        就地写池）。

        Returns: [num_tokens, hidden_size], model_dtype, contiguous
        """
        return self.model(
            inputs.input_ids,
            position_ids=inputs.position_ids,
            attn_metadata=self.attn_metadata_builder.build(inputs.raw_attn_metadata),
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
        if self.cudagraph_mode == "none":
            raise RuntimeError("未启用 cuda graph（cudagraph_mode='none'）")
        batch_sizes = self.cudagraph_dispatcher.batch_sizes
        token_sizes = self.cudagraph_dispatcher.token_sizes
        graph_pool = torch.cuda.graph_pool_handle()

        full_wrapper = CudaGraphWrapper(pool=graph_pool) if batch_sizes else None
        piecewise_wrapper: PiecewiseCudaGraphWrapper | None = None
        if token_sizes:
            config = self.model.config  # type: ignore[attr-defined]
            backbone = self.model.model  # type: ignore[attr-defined]
            piecewise_wrapper = PiecewiseCudaGraphWrapper(
                token_sizes[-1],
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

        # 按尺寸统一降序排列（同尺寸先 piecewise 后 full），使最大图最先在共享 graph
        # pool 占位，小图充分复用其中间激活显存。
        capture_plan: list[tuple[int, str]] = [
            *((size, "piecewise") for size in token_sizes),
            *((size, "full") for size in batch_sizes),
        ]
        capture_plan.sort(
            key=lambda item: (item[0], item[1] == "piecewise"), reverse=True
        )

        with cudagraph_capture_stream(self.device):
            for size, kind in capture_plan:
                if kind == "piecewise":
                    assert piecewise_wrapper is not None
                    piecewise_wrapper.warmup(
                        self.model, self.input_batch.prepare_dummy_piecewise(size)
                    )
                else:
                    assert full_wrapper is not None
                    full_wrapper.warmup(
                        self._run_backbone, self.input_batch.prepare_dummy_decode(size)
                    )
            synchronize(self.device)

            allocated_before = torch.cuda.memory_allocated(self.device)
            reserved_before = torch.cuda.memory_reserved(self.device)
            capture_start = time.perf_counter()
            for size, kind in capture_plan:
                if kind == "piecewise":
                    assert piecewise_wrapper is not None
                    piecewise_wrapper.capture(
                        self.model, self.input_batch.prepare_dummy_piecewise(size)
                    )
                else:
                    assert full_wrapper is not None
                    full_wrapper.capture(
                        self._run_backbone, self.input_batch.prepare_dummy_decode(size)
                    )
            synchronize(self.device)
        capture_ms = (time.perf_counter() - capture_start) * 1000.0
        capture_allocated_bytes = max(
            0, torch.cuda.memory_allocated(self.device) - allocated_before
        )
        capture_reserved_bytes = max(
            0, torch.cuda.memory_reserved(self.device) - reserved_before
        )

        self._cudagraph_wrapper = full_wrapper
        self._piecewise_cudagraph_wrapper = piecewise_wrapper
        return CudaGraphCaptureProfile(
            cudagraph_mode=self.cudagraph_mode,
            captured_batch_sizes=batch_sizes,
            capture_ms=capture_ms,
            capture_allocated_bytes=capture_allocated_bytes,
            capture_reserved_bytes=capture_reserved_bytes,
            static_buffer_bytes=self.input_batch.static_buffer_bytes,
            piecewise=(
                PiecewiseCaptureProfile(
                    captured_token_sizes=token_sizes,
                    num_segments=piecewise_wrapper.num_segments,
                    workspace_bytes=piecewise_wrapper.workspace_bytes,
                )
                if piecewise_wrapper is not None
                else None
            ),
        )

    def _require_cudagraph_wrapper(self) -> CudaGraphWrapper:
        if self._cudagraph_wrapper is None:
            raise RuntimeError("CUDA Graph 尚未录制，请先调用 capture_model()")
        return self._cudagraph_wrapper

    def _require_piecewise_cudagraph_wrapper(self) -> PiecewiseCudaGraphWrapper:
        if self._piecewise_cudagraph_wrapper is None:
            raise RuntimeError("Piecewise CUDA Graph 尚未录制，请先调用 capture_model()")
        return self._piecewise_cudagraph_wrapper

    def execute_model(
        self,
        seq_inputs: Sequence[SeqInput],
        *,
        new_blocks_by_batch_slot: Sequence[tuple[int, Sequence[int]]] = (),
        retired_batch_slots: Sequence[int] = (),
        should_capture_logits: bool = False,
    ) -> PagedStepOutput:
        """统一单步执行入口：消费 block table 增量 diff 组装静态缓冲输入、前向写池与图外按
        需采样。

        同一 batch 内可任意混合 Prefill（q_len > 1）、Chunked Prefill 与 Decode（q_len ==
        1）；仅 block_tables 按 retired_batch_slots / new_blocks_by_batch_slot 做跨步增量
        同步，其余步级一维输入按 seq_inputs 原地覆写静态缓冲并异步 H2D；按
        cudagraph_dispatch 分派至 Full Decode 整图、Piecewise 分段图（层间紧凑 Attention）
        或 eager，随后在图外仅对真实待采样位执行 compute_logits 与 greedy_sample。
        """
        self._step_timer.start_prepare()
        cudagraph_dispatch, padded_num_tokens = (
            self.cudagraph_dispatcher.dispatch_seq_inputs(seq_inputs)
        )
        step_inputs = self.input_batch.prepare_step(
            seq_inputs,
            new_blocks_by_batch_slot=new_blocks_by_batch_slot,
            retired_batch_slots=retired_batch_slots,
            cudagraph_dispatch=cudagraph_dispatch,
            padded_num_tokens=padded_num_tokens,
        )
        self._step_timer.start_model()
        if step_inputs.cudagraph_dispatch == "full":
            # [padded_num_seqs, hidden_size] 图内静态骨干输出 -> 图外仅对真实待采样行计算
            # lm_head
            hidden_states = self._require_cudagraph_wrapper()(step_inputs)
        elif step_inputs.cudagraph_dispatch == "piecewise":
            attn_metadata = self.attn_metadata_builder.build(
                step_inputs.raw_attn_metadata
            )
            hidden_states = self._require_piecewise_cudagraph_wrapper().replay(
                step_inputs.input_ids.shape[0],
                step_inputs.num_actual_tokens,
                attn_metadata,
                self.attn_backend,
                self._require_block_cache().kv_pools,
            )
        else:
            hidden_states = self._run_backbone(step_inputs)
        logits = self._compute_logits(hidden_states, step_inputs, len(seq_inputs))
        next_token, sampled_logits = greedy_sample(logits)
        timings = self._step_timer.finish()
        captured_logits = (
            sampled_logits.to(device="cpu", dtype=torch.float32, copy=True)
            if should_capture_logits
            else None
        )
        return PagedStepOutput(
            next_tokens=next_token.squeeze(-1).tolist(),
            model_ms=timings.model_ms,
            prepare_ms=timings.prepare_ms,
            host_submit_ms=timings.host_submit_ms,
            captured_logits=captured_logits,
        )


__all__ = [
    "PagedRunner",
    "SeqInput",
    "ModelInputs",
    "PagedStepOutput",
]
