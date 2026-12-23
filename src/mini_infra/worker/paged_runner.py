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
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple

import torch

from mini_infra.device import StagedStepTimer, resolve_device, synchronize
from mini_infra.model.attention import (
    AttentionBackend,
    AttentionBackendKind,
    AttentionMetadataBuilder,
    get_attn_backend,
)
from mini_infra.model.config import ModelConfig
from mini_infra.profiling import (
    NULL_PROFILER,
    BaseProfiler,
    OpLatencyBreakdown,
    ProfilerConfig,
    create_profiler,
)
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
from mini_infra.worker.resource_pool import WorkerResourcePool
from mini_infra.worker.sampler import greedy_sample

if TYPE_CHECKING:
    from mini_infra.worker.draft_proposer import (
        DraftModelProposer,
        DraftProposalOutput,
    )


@dataclass(frozen=True)
class PagedKVCachePoolSpecs:
    """PagedRunner 持有的 Target（及可选 Draft）physical block pool 纯元数据规格。"""

    target: PagedBlockPoolSpec
    draft: PagedBlockPoolSpec | None = None

    @property
    def total_bytes_per_block(self) -> int:
        return self.target.bytes_per_block + (
            self.draft.bytes_per_block if self.draft is not None else 0
        )

    @property
    def total_bytes(self) -> int:
        return self.target.total_bytes + (
            self.draft.total_bytes if self.draft is not None else 0
        )

    @property
    def draft_total_bytes(self) -> int:
        return self.draft.total_bytes if self.draft is not None else 0


class PagedStepOutput(NamedTuple):
    """单步 Paged 执行的产出（Prefill / Chunked Prefill / Decode / Verify 混批共用）。

    next_tokens:       按 logits_indices 次序采样的下一个 Token ID 列表（启用块验证时
                       为各序列新采样有效 Token 的展平列表）
    model_ms:          模型前向 + 就地写池 + 采样（及可选设备端验证）设备耗时（ms）
    prepare_ms:        InputBatch 增量更新 + 异步 H2D 耗时（ms）
    host_submit_ms:    模型前向 + 采样的 CPU 侧提交耗时（ms，CUDA 下不含末尾
                       synchronize 等待时间）
    captured_logits:   [num_sampled, vocab_size], float32, cpu, contiguous（未启用采
                       集时为 None）
    sampled_token_ids: 启用 Speculative Verify 时按待采样序列给出的新采样 Token 元组
                       （不含上轮末位，每项长度恒为 num_accepted + 1，含已接受草稿 +
                       Correction / Bonus）；未启用时为 None
    """

    next_tokens: list[int]
    model_ms: float
    prepare_ms: float
    host_submit_ms: float = 0.0
    captured_logits: torch.Tensor | None = None
    sampled_token_ids: tuple[tuple[int, ...], ...] | None = None


class PagedRunner:
    """Paged KV Cache 场景专职执行器：持有 Target/Draft 模型、drafter、physical block
    pool 与持久化 InputBatch，驱动任意变长混批前向。

    - 主路径接收 ModelConfig 与 device（及可选 speculative 配置与共享
      WorkerResourcePool）构造，在 __init__ 内校验参数并经非空成员 self._resource_pool
      完成 Target 与内部 drafter 权重加载（构造即完备，无未加载中间态）；
    - 内存模型注入（Test-only / legacy-bridge）请使用 PagedRunner.from_models(...)；
    - 有状态 InputBatch 由 initialize_input_batch(max_blocks_per_req) 预分配并持有，
      physical block pool（PagedBlockCache）由 initialize_kv_cache(num_blocks) 独立分配并
      持有，两者职责正交，运行期零输入张量动态分配；
    - 单一入口 execute_model(seq_inputs, ...) 消费增量 diff，统一承接 Prefill、Chunked
      Prefill、Decode 及混批；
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
        speculative_method: Literal["draft-model"] | None = None,
        num_speculative_tokens: int | None = None,
        draft_model_config: ModelConfig | None = None,
        profiler_config: ProfilerConfig | None = None,
        resource_pool: WorkerResourcePool | None = None,
    ):
        is_speculative = self._validate_speculative_args(
            speculative_method=speculative_method,
            num_speculative_tokens=num_speculative_tokens,
            draft_model_config=draft_model_config,
        )
        self._init_common(
            model_config=model_config,
            device=resolve_device(device),
            block_size=block_size,
            pad_token_id=pad_token_id,
            attention_backend=attention_backend,
            cudagraph_mode=cudagraph_mode,
            profiler_config=profiler_config,
            resource_pool=resource_pool,
        )
        loaded_model = self._resource_pool.acquire_model(model_config, self.device)
        self._bind_model(loaded_model)
        if is_speculative:
            assert num_speculative_tokens is not None
            assert draft_model_config is not None
            try:
                self.drafter = self._create_drafter(
                    loaded_model,
                    num_speculative_tokens=num_speculative_tokens,
                    draft_model_config=draft_model_config,
                    attention_backend=attention_backend,
                )
            except Exception:
                self.close()
                raise

    @staticmethod
    def _validate_speculative_args(
        *,
        speculative_method: Literal["draft-model"] | None,
        num_speculative_tokens: int | None,
        draft_model_config: ModelConfig | None,
    ) -> bool:
        """在读盘加载权重前校验 speculative 参数组合，返回是否启用 drafter。"""
        if (
            speculative_method is None
            and num_speculative_tokens is None
            and draft_model_config is None
        ):
            return False
        if speculative_method != "draft-model":
            raise ValueError(f"不支持的 speculative method: {speculative_method!r}")
        if num_speculative_tokens is None or draft_model_config is None:
            raise ValueError(
                "speculative_method='draft-model' 必须同时提供 "
                "num_speculative_tokens 与 draft_model_config"
            )
        return True

    def _init_common(
        self,
        *,
        model_config: ModelConfig | None,
        device: torch.device,
        block_size: int,
        pad_token_id: int,
        attention_backend: AttentionBackendKind,
        cudagraph_mode: CudaGraphMode | str,
        profiler_config: ProfilerConfig | None = None,
        resource_pool: WorkerResourcePool | None = None,
    ) -> None:
        resolved_mode = CudaGraphMode.from_str(cudagraph_mode)
        if resolved_mode is not CudaGraphMode.NONE and device.type != "cuda":
            raise ValueError(f"cuda graph 仅支持 CUDA 设备，实际为 {device}")
        self.model_config: ModelConfig | None = model_config
        self.device = device
        self.block_size = block_size
        self.pad_token_id = pad_token_id
        self.cudagraph_mode: CudaGraphMode = resolved_mode
        self.attn_backend: AttentionBackend = get_attn_backend(attention_backend)
        self._profiler_config: ProfilerConfig | None = profiler_config
        self.profiler: BaseProfiler = NULL_PROFILER
        self._is_resource_pool_owned = resource_pool is None
        self._resource_pool: WorkerResourcePool = (
            resource_pool if resource_pool is not None else WorkerResourcePool()
        )
        self.drafter: DraftModelProposer | None = None
        self._model: torch.nn.Module | None = None
        self._dtype: torch.dtype | None = None
        self._attn_metadata_builder: AttentionMetadataBuilder | None = None
        self._block_cache: PagedBlockCache | None = None
        self._input_batch: InputBatch | None = None
        self._cudagraph_dispatcher: CudaGraphDispatcher | None = None
        self._full_cudagraph_wrapper: CudaGraphWrapper | None = None
        self._piecewise_cudagraph_wrapper: PiecewiseCudaGraphWrapper | None = None
        self._step_timer = StagedStepTimer(self.device)

    def _bind_model(self, model: torch.nn.Module) -> None:
        """将已加载权重绑定至当前 Runner 并构建配对 attention metadata builder。"""
        param = next(model.parameters())
        if param.device != self.device:
            raise ValueError(
                f"model 设备 {param.device} 必须与 runner 设备 {self.device} 一致"
            )
        self._model = model
        self._dtype = param.dtype
        self._attn_metadata_builder = self.attn_backend.get_builder_cls()(
            self.block_size, self._dtype
        )
        self.profiler = create_profiler(
            self._profiler_config, device=self.device, model=self._model
        )

    @classmethod
    def from_models(
        cls,
        model: torch.nn.Module,
        block_size: int,
        pad_token_id: int = 0,
        attention_backend: AttentionBackendKind = "eager",
        *,
        cudagraph_mode: CudaGraphMode | str = CudaGraphMode.NONE,
        draft_model: torch.nn.Module | None = None,
        num_speculative_tokens: int | None = None,
        profiler_config: ProfilerConfig | None = None,
        resource_pool: WorkerResourcePool | None = None,
    ) -> PagedRunner:
        """Test-only / legacy-bridge：直接绑定内存中已加载的 Target（与可选 Draft）
        模型。"""
        if (draft_model is None) != (num_speculative_tokens is None):
            raise ValueError(
                "draft_model 与 num_speculative_tokens 必须同时提供或同时省略"
            )
        obj = cls.__new__(cls)
        obj._init_common(
            model_config=None,
            device=next(model.parameters()).device,
            block_size=block_size,
            pad_token_id=pad_token_id,
            attention_backend=attention_backend,
            cudagraph_mode=cudagraph_mode,
            profiler_config=profiler_config,
            resource_pool=resource_pool,
        )
        obj._bind_model(model)
        obj.drafter = (
            obj._create_drafter_from_model(
                draft_model,
                num_speculative_tokens,
                pad_token_id,
                attention_backend,
            )
            if draft_model is not None
            else None
        )
        return obj

    def _create_drafter(
        self,
        target_model: torch.nn.Module,
        *,
        num_speculative_tokens: int,
        draft_model_config: ModelConfig,
        attention_backend: AttentionBackendKind,
    ) -> DraftModelProposer:
        """构造并加载与 Target 配对的内部 DraftModelProposer（共享
        self._resource_pool）。"""
        from mini_infra.worker.draft_proposer import DraftModelProposer

        return DraftModelProposer(
            draft_model_config,
            self.device,
            self.block_size,
            num_speculative_tokens,
            self.pad_token_id,
            attention_backend,
            cudagraph_mode=self.cudagraph_mode,
            resource_pool=self._resource_pool,
            target_model=target_model,
        )

    def _create_drafter_from_model(
        self,
        draft_model: torch.nn.Module,
        num_speculative_tokens: int | None,
        pad_token_id: int,
        attention_backend: AttentionBackendKind,
    ) -> DraftModelProposer:
        """校验 Draft Model 设备与词表并实例化内存绑定 DraftModelProposer。"""
        assert num_speculative_tokens is not None
        draft_device = next(draft_model.parameters()).device
        if draft_device != self.device:
            raise ValueError(
                f"draft_model 设备 {draft_device} 必须与 target model "
                f"设备 {self.device} 一致"
            )
        target_vocab_size = self.model.config.vocab_size  # type: ignore[attr-defined]
        draft_vocab_size = draft_model.config.vocab_size  # type: ignore[attr-defined]
        if draft_vocab_size != target_vocab_size:
            raise ValueError(
                f"draft_model vocab_size={draft_vocab_size} 必须与 "
                f"target model vocab_size={target_vocab_size} 一致"
            )
        from mini_infra.worker.draft_proposer import DraftModelProposer

        return DraftModelProposer.from_model(
            draft_model,
            self.block_size,
            num_speculative_tokens,
            pad_token_id,
            attention_backend,
            cudagraph_mode=self.cudagraph_mode,
            resource_pool=self._resource_pool,
        )

    @property
    def model(self) -> torch.nn.Module:
        """返回已加载的 Target 模型（close() 后访问报错）。"""
        if self._model is None:
            raise RuntimeError("PagedRunner 已关闭，无法访问 model")
        return self._model

    @property
    def dtype(self) -> torch.dtype:
        """返回已加载 Target 模型的权重精度（close() 后访问报错）。"""
        if self._dtype is None:
            raise RuntimeError("PagedRunner 已关闭，无法访问 dtype")
        return self._dtype

    @property
    def attn_metadata_builder(self) -> AttentionMetadataBuilder:
        """返回与 Target 模型精度配对的 attention metadata builder（close() 后报错）。"""
        if self._attn_metadata_builder is None:
            raise RuntimeError("PagedRunner 已关闭，无法访问 attn_metadata_builder")
        return self._attn_metadata_builder

    def start_profile(self) -> None:
        """启动本 Worker 持有的 Profiler 采集状态机（幂等）。"""
        self.profiler.start()

    def stop_profile(self) -> None:
        """停止本 Worker 持有的 Profiler 采集状态机（幂等）。"""
        self.profiler.stop()

    def step_profile(self) -> None:
        """推进单步剖析窗口计数（WAITING 延迟倒数 / ACTIVE 步数上限）。"""
        self.profiler.step()

    def profile_range(self, name: str) -> AbstractContextManager[None]:
        """在活跃剖析窗口内标注语义区间（如 phase:prefill / phase:decode /
        phase:draft）。"""
        return self.profiler.range(name)

    def get_latency_breakdown(self) -> OpLatencyBreakdown | None:
        """解析最近一轮剖析采集的算子分类与模块耗时归因。"""
        return self.profiler.get_latency_breakdown()

    @property
    def has_drafter(self) -> bool:
        """当前 PagedRunner 是否配置了内部 drafter。"""
        return self.drafter is not None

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
        if self.drafter is not None:
            self.drafter.initialize_input_batch(
                max_blocks_per_req,
                max_num_reqs=max_num_reqs,
                max_num_tokens=resolved_max_tokens,
            )

    def initialize_kv_cache(self, num_blocks: int) -> PagedKVCachePoolSpecs:
        """按上层下发的物理块数分配并持有 Target（及可选 Draft）physical block pool，
        返回不含张量的纯元数据规格。

        物理张量生命周期归 Runner 独占，Engine 仅持返回的 PagedKVCachePoolSpecs 做显存
        计量。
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
        draft_spec = (
            self.drafter.initialize_kv_cache(num_blocks)
            if self.drafter is not None
            else None
        )
        return PagedKVCachePoolSpecs(target=self._block_cache.spec, draft=draft_spec)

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
        """清理已完成请求的常驻 batch_slot_idx 状态（同步清理内部 drafter）。"""
        self.input_batch.retire_batch_slots(retired_batch_slots)
        if self.drafter is not None:
            self.drafter.retire_batch_slots(retired_batch_slots)

    def clear_batch(self) -> None:
        """清空 InputBatch 中全部活跃槽位映射（同步清空内部 drafter，不释放静态缓冲）。"""
        self.input_batch.clear()
        if self.drafter is not None:
            self.drafter.clear_batch()

    def close(self) -> None:
        """确定性释放 Profiler、模型引用、physical block pool、CUDA Graph 与内部
        drafter 句柄（幂等）。"""
        self.profiler.stop()
        self.profiler = NULL_PROFILER
        if self.drafter is not None:
            self.drafter.close()
        self._full_cudagraph_wrapper = None
        self._piecewise_cudagraph_wrapper = None
        self._block_cache = None
        if self._is_resource_pool_owned:
            self._resource_pool.close()
        self._input_batch = None
        self._cudagraph_dispatcher = None
        self._model = None
        self._dtype = None
        self._attn_metadata_builder = None

    def _run_backbone(self, inputs: ModelInputs | FullCaptureInputs) -> torch.Tensor:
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
                        self._run_backbone,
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
        self._piecewise_cudagraph_wrapper = piecewise_wrapper
        profile = CudaGraphCaptureProfile(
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
        if self.drafter is not None:
            self.drafter.capture_model()
        return profile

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
    ) -> PagedStepOutput:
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
        self._step_timer.start_model()
        if step_inputs.cudagraph_mode is CudaGraphMode.FULL_DECODE:
            # [padded_num_seqs, hidden_size] 图内静态骨干输出 -> 图外仅对真实待采样行计算
            # lm_head
            hidden_states = self._require_full_cudagraph_wrapper().replay(
                step_inputs.input_ids.shape[0]
            )
        elif step_inputs.cudagraph_mode is CudaGraphMode.PIECEWISE:
            attn_metadata = self.attn_metadata_builder.build(
                step_inputs.raw_attn_metadata
            )
            hidden_states = self._require_piecewise_cudagraph_wrapper().replay(
                step_inputs.input_ids.shape[0],
                attn_metadata,
                self.attn_backend,
                self._require_block_cache().kv_pools,
            )
        else:
            hidden_states = self._run_backbone(step_inputs)
        logits = self._compute_logits(hidden_states, step_inputs, len(seq_inputs))
        next_token, sampled_logits = greedy_sample(logits)
        rejection_output = (
            verify_flat_target_tokens(next_token.squeeze(-1), draft_tokens_by_sampled_seq)
            if draft_tokens_by_sampled_seq is not None
            else None
        )
        timings = self._step_timer.finish()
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
        return PagedStepOutput(
            next_tokens=next_tokens,
            model_ms=timings.model_ms,
            prepare_ms=timings.prepare_ms,
            host_submit_ms=timings.host_submit_ms,
            captured_logits=captured_logits,
            sampled_token_ids=sampled_token_ids,
        )

    def propose_draft_tokens(
        self,
        seq_inputs: Sequence[SeqInput],
        sampled_token_ids_by_sampled_seq: Sequence[Sequence[int]],
        *,
        max_draft_tokens_by_sampled_seq: Sequence[int],
        block_table_update: BlockTableUpdate | None = None,
        eos_token_id: int | None = None,
        should_populate_prefix_cache: bool = False,
    ) -> DraftProposalOutput:
        """调用内部 drafter 在 Target 验证后连续完成新一轮候选 Token 提议。"""
        if self.drafter is None:
            raise RuntimeError("当前 PagedRunner 未配置 drafter，无法执行草稿提议")
        return self.drafter.propose(
            seq_inputs,
            sampled_token_ids_by_sampled_seq,
            max_draft_tokens_by_sampled_seq=max_draft_tokens_by_sampled_seq,
            block_table_update=block_table_update,
            eos_token_id=eos_token_id,
            should_populate_prefix_cache=should_populate_prefix_cache,
        )


__all__ = [
    "BlockTableUpdate",
    "ModelInputs",
    "PagedKVCachePoolSpecs",
    "PagedRunner",
    "PagedStepOutput",
    "SeqInput",
]
