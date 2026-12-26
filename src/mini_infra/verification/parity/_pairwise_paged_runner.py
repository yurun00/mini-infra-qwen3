"""CUDA Graph Runner 级双路同步步进比对器（PairwisePagedRunner）。

供 compare_cuda_graph.py（真实权重 CLI 验证）与 tests/gpu/parity/test_cuda_graph_parity.py
（tiny 模型全场景回归）共用：共享同一份 KVCacheManager 块分配，同步驱动关闭 / 开启
cuda-graph 的
两个 ModelRunner，收集每步 Decode Logits 误差，并在终态直接整池比对双侧 physical block
pool
（排除 padded decode 伪序列独占的 null block slot 0）与未使用 batch slot 隔离性。
"""

from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import NamedTuple

import torch

from mini_infra.config import (
    AttentionBackendKind,
    CudaGraphMode,
)
from mini_infra.core import KVCacheManager
from mini_infra.model import ModelConfig
from mini_infra.verification.numerics import are_tensors_finite, logits_abs_error
from mini_infra.worker import (
    BlockTableUpdate,
    CudaGraphCaptureProfile,
    ModelRunner,
    SeqInput,
    WorkerResourcePool,
    bind_resource_pool,
    get_active_resource_pool,
)


class KVAndIsolationReport(NamedTuple):
    """PairwisePagedRunner 终态 KV 精度、padding row 截断与显存/batch slot 隔离检查汇总。

    max_kv_error:     逐元素最大绝对误差 |ref - cand|；
    max_kv_rel_error: 按参考幅值下界 1.0 归一化的最大误差 |ref - cand| / max(|ref|, 1.0)
                      （|ref| <= 1 退化为绝对误差，高幅值 K/V 按相对误差判定，避免深层大权
                      重 k_norm 放大
                      M=3 vs M=4 float32 GEMM 累加微差导致误报）。
    """

    is_kv_finite: bool
    max_kv_error: float
    max_kv_rel_error: float
    is_pool_isolated: bool
    is_padding_rows_trimmed: bool
    is_inactive_batch_slots_isolated: bool


class PairwisePagedRunner:
    """共享 KVCacheManager 块分配的双 ModelRunner（关闭 vs 开启 cuda-graph）同步步进比对
    器。"""

    def __init__(
        self,
        model_config: ModelConfig,
        device: torch.device | str,
        *,
        block_size: int,
        num_blocks: int,
        max_blocks_per_req: int,
        max_num_reqs: int,
        max_num_tokens: int,
        attention_backend: AttentionBackendKind,
        cudagraph_mode: CudaGraphMode = CudaGraphMode.FULL_DECODE,
    ) -> None:
        self.block_size = block_size
        self.max_num_reqs = max_num_reqs
        self.cudagraph_mode = CudaGraphMode.from_str(cudagraph_mode)
        self.manager = KVCacheManager(block_size=block_size, num_blocks=num_blocks)
        active_pool = get_active_resource_pool()
        self._is_pool_owned = active_pool is None
        self._resource_pool = (
            active_pool if active_pool is not None else WorkerResourcePool()
        )
        with bind_resource_pool(self._resource_pool):
            self.baseline_runner = ModelRunner(
                model_config,
                device,
                block_size=block_size,
                attention_backend=attention_backend,
                cudagraph_mode=CudaGraphMode.NONE,
            )
            self.graph_runner = ModelRunner(
                model_config,
                device,
                block_size=block_size,
                attention_backend=attention_backend,
                cudagraph_mode=self.cudagraph_mode,
            )
        for runner in (self.baseline_runner, self.graph_runner):
            runner.initialize_input_batch(
                max_blocks_per_req,
                max_num_reqs=max_num_reqs,
                max_num_tokens=max_num_tokens,
            )
            runner.initialize_kv_cache(num_blocks)

        self.history_by_batch_slot: dict[int, list[int]] = {}
        self._ever_used_batch_slots: set[int] = set()

        self.is_tokens_matched = True
        self.is_logits_finite = True
        self.is_padding_rows_trimmed = True
        self.step_logit_errors: list[float] = []
        self.decode_step_logit_errors: list[float] = []

    def close(self) -> None:
        """释放双侧 ModelRunner 与私有资源池（幂等）。"""
        self.baseline_runner.close()
        self.graph_runner.close()
        if self._is_pool_owned:
            self._resource_pool.close()

    def __enter__(self) -> "PairwisePagedRunner":
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def capture(self) -> CudaGraphCaptureProfile:
        """录制开启 cuda-graph 一侧的骨干 CUDA Graph 并返回录制剖析。"""
        return self.graph_runner.capture_model()

    def prefill(
        self, prompts_by_batch_slot: Mapping[int, Sequence[int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """执行纯 Prefill 步，返回 (baseline_logits, graph_logits)。"""
        return self.step(prompts_by_batch_slot=prompts_by_batch_slot)

    def decode(
        self, batch_slots: Sequence[int], *, retired_batch_slots: Sequence[int] = ()
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """执行纯 Decode 步（可同时回收已退场 batch slot），返回 (baseline_logits,
        graph_logits)。"""
        return self.step(
            decode_batch_slots=batch_slots, retired_batch_slots=retired_batch_slots
        )

    def step(
        self,
        *,
        prompts_by_batch_slot: Mapping[int, Sequence[int]] | None = None,
        decode_batch_slots: Sequence[int] = (),
        retired_batch_slots: Sequence[int] = (),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """执行单步（Decode 在前、Prefill 在后），以 baseline Token 做 teacher forcing 并
        返回双侧 Logits。"""
        for batch_slot_idx in retired_batch_slots:
            self.manager.free(batch_slot_idx)
            del self.history_by_batch_slot[batch_slot_idx]
        prompts_map = prompts_by_batch_slot or {}

        seq_inputs: list[SeqInput] = []
        new_blocks_by_batch_slot: list[tuple[int, tuple[int, ...]]] = []
        for batch_slot_idx in decode_batch_slots:
            history = self.history_by_batch_slot[batch_slot_idx]
            allocated = self.manager.allocate_slots(batch_slot_idx, 1)
            assert allocated is not None
            if allocated:
                new_blocks_by_batch_slot.append((batch_slot_idx, allocated))
            seq_inputs.append(SeqInput(batch_slot_idx, (history[-1],), len(history) - 1))
        for batch_slot_idx, prompt in prompts_map.items():
            tokens = list(prompt)
            self._ever_used_batch_slots.add(batch_slot_idx)
            self.history_by_batch_slot[batch_slot_idx] = tokens
            allocated = self.manager.allocate_slots(batch_slot_idx, len(tokens))
            assert allocated is not None
            new_blocks_by_batch_slot.append((batch_slot_idx, allocated))
            seq_inputs.append(SeqInput(batch_slot_idx, tokens, 0))

        block_table_update = BlockTableUpdate(
            new_blocks_by_batch_slot=new_blocks_by_batch_slot,
            retired_batch_slots=retired_batch_slots,
        )
        baseline_out = self.baseline_runner.execute_model(
            seq_inputs,
            block_table_update=block_table_update,
            should_capture_logits=True,
        )
        graph_out = self.graph_runner.execute_model(
            seq_inputs,
            block_table_update=block_table_update,
            should_capture_logits=True,
        )
        assert baseline_out.captured_logits is not None
        assert graph_out.captured_logits is not None

        has_expected_output_rows = len(graph_out.next_tokens) == len(
            seq_inputs
        ) and graph_out.captured_logits.shape[0] == len(seq_inputs)
        self.is_padding_rows_trimmed &= has_expected_output_rows
        self.is_tokens_matched &= baseline_out.next_tokens == graph_out.next_tokens
        self.is_logits_finite &= are_tensors_finite(
            (baseline_out.captured_logits, graph_out.captured_logits)
        )
        step_logit_error = logits_abs_error(
            baseline_out.captured_logits, graph_out.captured_logits
        )[0]
        self.step_logit_errors.append(step_logit_error)
        is_pure_decode = not prompts_map and bool(decode_batch_slots)
        if is_pure_decode:
            self.decode_step_logit_errors.append(step_logit_error)

        # 用 baseline 采样出的 Token 推进历史（teacher forcing），保证双侧输入逐步对齐。
        for seq_input, token in zip(seq_inputs, baseline_out.next_tokens):
            self.history_by_batch_slot[seq_input.batch_slot_idx].append(token)
        return baseline_out.captured_logits, graph_out.captured_logits

    def _are_never_used_batch_slots_zero(self) -> bool:
        """校验全程未被分配过的 batch slot 在常驻块表 GPU 缓冲中保持全零。"""
        never_used_batch_slots = [
            batch_slot_idx
            for batch_slot_idx in range(self.max_num_reqs)
            if batch_slot_idx not in self._ever_used_batch_slots
        ]
        if not never_used_batch_slots:
            return True
        block_tables_by_batch_slot_gpu = (
            self.graph_runner.input_batch._block_tables_by_batch_slot.gpu
        )
        return not bool(
            block_tables_by_batch_slot_gpu[never_used_batch_slots].any().item()
        )

    def check_kv_and_isolation(self) -> KVAndIsolationReport:
        """直接整池比对双侧 physical block pool（full-decode 时排除伪序列独占 slot 0）。

        因双侧共享同一 KVCacheManager 且输入完全同构，展平后切片同时覆盖活跃
        Prompt/Decode、退场复用块尾部、未分配块、活跃末块未写尾部及 null block
        其余偏移（纯 piecewise 下连 slot 0 也一并校验全零）。
        """
        baseline_pools = self.baseline_runner._require_block_cache().kv_pools
        graph_pools = self.graph_runner._require_block_cache().kv_pools
        start_slot = 1 if self.cudagraph_mode.has_full else 0
        is_kv_finite = True
        max_kv_error = 0.0
        max_kv_rel_error = 0.0
        is_pool_isolated = True
        for ref_layer, cand_layer in zip(baseline_pools, graph_pools):
            for ref_pool, cand_pool in zip(ref_layer, cand_layer):
                # 整池含 slot 0 均须有限，防止 padded decode 伪序列向 null block 写入
                # NaN/Inf。
                if not bool(torch.isfinite(cand_pool).all().item()):
                    is_kv_finite = False
                num_kv_heads, head_dim = ref_pool.shape[2], ref_pool.shape[3]
                # [num_blocks * block_size - start_slot, H_kv, D]：含 full-decode 时跳过
                # 伪序列独占的 slot 0（block 0, offset 0），纯 piecewise 校验全部 slot。
                ref_slots = ref_pool.view(-1, num_kv_heads, head_dim)[start_slot:]
                cand_slots = cand_pool.view(-1, num_kv_heads, head_dim)[start_slot:]
                # baseline 未写过的空白物理 slot 在 graph 侧也必须严格保持全零（低精度下同
                # 样硬校验）。
                unwritten_slots = ~ref_slots.any(dim=(1, 2))
                if bool(cand_slots[unwritten_slots].any().item()):
                    is_pool_isolated = False
                ref_fp32 = ref_slots.float()
                abs_diff = (ref_fp32 - cand_slots.float()).abs()
                slot_error = abs_diff.max().item()
                slot_rel_error = (abs_diff / ref_fp32.abs().clamp(min=1.0)).max().item()
                max_kv_error = max(max_kv_error, slot_error)
                max_kv_rel_error = max(max_kv_rel_error, slot_rel_error)
        return KVAndIsolationReport(
            is_kv_finite=is_kv_finite,
            max_kv_error=max_kv_error,
            max_kv_rel_error=max_kv_rel_error,
            is_pool_isolated=is_pool_isolated,
            is_padding_rows_trimmed=self.is_padding_rows_trimmed,
            is_inactive_batch_slots_isolated=self._are_never_used_batch_slots_zero(),
        )


__all__ = [
    "KVAndIsolationReport",
    "PairwisePagedRunner",
]
