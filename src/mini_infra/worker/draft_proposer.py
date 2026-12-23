"""Worker 侧无状态 Draft 提议执行器（DraftModelProposer，归属 ④ worker data plane）。

核心设计：
- 内部复用独立 PagedRunner（拥有 Draft 专属 physical block pool、InputBatch 与可选
  CUDA Graph），但与 Target 消费完全同源的 block table 增量 diff（retired / truncated /
  new），物理块号 b 同时索引 Target 与 Draft 两个 physical block pool 的第 b 块；
- 无状态设计（零 RequestState、零 request_idx、零 draft_cache_length）：每步 Target
  验证完成后，直接由本步 Target 的 seq_inputs 与验证结果构造 Draft Step 0（同步
  Prefill chunk 或追平 Verify 产出 d_0），再执行至多 K - 1 次纯 1-Token Decode 续步；
- Prefix caching 严格双池一致：Prefill / 重算块与 Verify 通过区间（含全接受且本步结束
  时的末位候选 d_{k-1}）均在同一步内写入 Draft physical block pool，保证任何登记进
  BlockPool 的 cached block 在双池均含已验证 K/V。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch

from mini_infra.model.attention import AttentionBackendKind
from mini_infra.model.config import ModelConfig, model_dtype_from_config
from mini_infra.model.loader import resolve_model_directory
from mini_infra.worker.cuda_graph import CudaGraphCaptureProfile
from mini_infra.worker.cudagraph_dispatcher import CudaGraphMode
from mini_infra.worker.input_batch import BlockTableUpdate, SeqInput
from mini_infra.worker.paged_block_cache import PagedBlockPoolSpec
from mini_infra.worker.paged_runner import PagedRunner


class DraftProposalOutput(NamedTuple):
    """单步 Target 验证后 DraftModelProposer 产出的新一轮候选与计时拆分。

    draft_tokens_by_sampled_seq: 与 Target seq_inputs 中 num_sampled_tokens > 0 的序列
                                 一一对应的候选 Token 元组（长度为 0..max_draft_tokens）
    draft_model_ms:              Draft 全部前向步（Step 0 + 续步）的模型耗时之和（ms）
    draft_prepare_ms:            Draft 全部前向步的 InputBatch 准备与 H2D 耗时之和（ms）
    num_forward_steps:           本次提议实际执行的 Draft 前向步数（0..K）
    """

    draft_tokens_by_sampled_seq: tuple[tuple[int, ...], ...]
    draft_model_ms: float
    draft_prepare_ms: float
    num_forward_steps: int


class _Step0Plan(NamedTuple):
    """Step 0 追平/同步步的内部执行计划。

    seq_inputs:                    [num_step0_seqs]，纯 1-Token 在前、多 Token 在后
    sampled_seq_idx_by_batch_slot: batch_slot_idx -> sampled_seq_idx（仅含 Step 0 采样位）
    next_draft_limits:             [num_sampled_seqs]，各待采样序列下一轮允许的新草稿上限
    """

    seq_inputs: list[SeqInput]
    sampled_seq_idx_by_batch_slot: dict[int, int]
    next_draft_limits: list[int]


class _ActiveDraftSeq(NamedTuple):
    """续步（Steps 1..K-1）中仍需继续生成的单条活跃草稿序列。"""

    sampled_seq_idx: int
    batch_slot_idx: int
    next_pos: int
    last_token_id: int


class DraftModelProposer:
    """驻留 data plane（worker/）的 Draft Model 提议执行器。

    不感知 control plane 请求对象或排队策略，仅接收物理 batch_slot_idx、Token ID 与
    同源 block table 增量 diff。主路径按 ModelConfig 构造并在 load_model(target_model)
    中加载权重（同目录同精度自动复用 Target 权重）；内存模型注入请使用 from_model()。
    """

    def __init__(
        self,
        model_config: ModelConfig,
        device: torch.device | str,
        block_size: int,
        num_speculative_tokens: int,
        pad_token_id: int = 0,
        attention_backend: AttentionBackendKind = "eager",
        *,
        cudagraph_mode: CudaGraphMode | str = CudaGraphMode.NONE,
    ) -> None:
        if num_speculative_tokens < 1:
            raise ValueError("num_speculative_tokens 必须大于 0")
        self.num_speculative_tokens = num_speculative_tokens
        self.runner = PagedRunner(
            model_config,
            device,
            block_size,
            pad_token_id,
            attention_backend,
            cudagraph_mode=cudagraph_mode,
        )

    @classmethod
    def from_model(
        cls,
        draft_model: torch.nn.Module,
        block_size: int,
        num_speculative_tokens: int,
        pad_token_id: int = 0,
        attention_backend: AttentionBackendKind = "eager",
        *,
        cudagraph_mode: CudaGraphMode | str = CudaGraphMode.NONE,
    ) -> DraftModelProposer:
        """Test-only / legacy-bridge：直接绑定内存中已加载的 Draft Model（跳过磁盘
        load_model）。"""
        if num_speculative_tokens < 1:
            raise ValueError("num_speculative_tokens 必须大于 0")
        obj = cls.__new__(cls)
        obj.num_speculative_tokens = num_speculative_tokens
        obj.runner = PagedRunner.from_models(
            draft_model,
            block_size=block_size,
            pad_token_id=pad_token_id,
            attention_backend=attention_backend,
            cudagraph_mode=cudagraph_mode,
        )
        return obj

    def load_model(
        self,
        target_model: torch.nn.Module,
        *,
        target_dir: str | None = None,
    ) -> None:
        """按内部 runner.model_config 加载 Draft 权重并校验与 Target 同设备、同
        vocab_size。

        当 Draft 解析目录与 target_dir 相同且目标精度一致时，直接零拷贝复用
        target_model（自草稿场景不翻倍权重显存）。
        """
        model_config = self.runner.model_config
        if model_config is None:
            raise RuntimeError(
                "当前 DraftModelProposer 为内存模型注入实例，不支持调用 load_model()"
            )
        target_param = next(target_model.parameters())
        if self.runner.device != target_param.device:
            raise ValueError(
                f"draft_model 设备 {self.runner.device} 必须与 target model "
                f"设备 {target_param.device} 一致"
            )
        draft_dir = resolve_model_directory(model_config.model, model_config.revision)
        desired_dtype = model_config.torch_dtype
        if (
            target_dir is not None
            and draft_dir == target_dir
            and (
                desired_dtype
                if desired_dtype is not None
                else model_dtype_from_config(target_model.config)  # type: ignore[arg-type]
            )
            == target_param.dtype
        ):
            self.runner.bind_model(target_model)
        else:
            self.runner.load_model()

        target_vocab_size = target_model.config.vocab_size  # type: ignore[attr-defined]
        draft_vocab_size = self.runner.model.config.vocab_size  # type: ignore[attr-defined]
        if draft_vocab_size != target_vocab_size:
            self.runner.close()
            raise ValueError(
                f"draft_model vocab_size={draft_vocab_size} 必须与 "
                f"target model vocab_size={target_vocab_size} 一致"
            )

    def initialize_input_batch(
        self,
        max_blocks_per_req: int,
        *,
        max_num_reqs: int = 64,
        max_num_tokens: int,
    ) -> None:
        """预分配 Draft InputBatch（自动留出 + max_num_reqs 余量，保证 Step 0 恒为单步）。

        Prefill 尾块在 Step 0 会追加 1 个刚由 Target 采样的首 Token，因此单步最大 Token
        数上界为 target max_num_tokens + max_num_reqs。
        """
        self.runner.initialize_input_batch(
            max_blocks_per_req,
            max_num_reqs=max_num_reqs,
            max_num_tokens=max_num_tokens + max_num_reqs,
        )

    def initialize_kv_cache(self, num_blocks: int) -> PagedBlockPoolSpec:
        """按与 Target 相同的 num_blocks 分配 Draft 专属 physical block pool。"""
        return self.runner.initialize_kv_cache(num_blocks).target

    def capture_model(self) -> CudaGraphCaptureProfile:
        """按 cudagraph_mode 为 Draft 录制骨干 CUDA Graph。"""
        return self.runner.capture_model()

    def clear_batch(self) -> None:
        """清空 Draft InputBatch 活跃槽位映射。"""
        self.runner.clear_batch()

    def retire_batch_slots(self, retired_batch_slots: Sequence[int]) -> None:
        """清理已完成请求的常驻 batch_slot_idx。"""
        self.runner.retire_batch_slots(retired_batch_slots)

    def close(self) -> None:
        """释放 Draft Runner 持有的显存句柄，幂等可重入。"""
        self.runner.close()

    @staticmethod
    def _build_sampled_step0_seq_input(
        seq: SeqInput,
        sampled_token_ids: Sequence[int],
        *,
        next_draft_limit: int,
        eos_pos: int | None,
        should_populate_prefix_cache: bool,
    ) -> SeqInput | None:
        """根据 Target 单条待采样序列的验证结果构造 Draft Step 0 的 SeqInput（跳过则返回
        None）。"""
        num_accepted_tokens = len(sampled_token_ids) - 1
        num_prev_draft_tokens = seq.num_sampled_tokens - 1

        # 1. 按本步形态确定 Draft 尚欠写入的已提交前序 Token 与起始位置
        if num_prev_draft_tokens == 0:
            # 无草稿步（Prefill / 重算尾块或普通 1-Token Decode）：Draft 尚未计算
            # seq.token_ids 的 K/V。
            missing_kv_tokens: Sequence[int] = seq.token_ids
            start_pos = seq.start_pos
        elif num_accepted_tokens < num_prev_draft_tokens:
            # Verify 部分接受：[0, start_pos + 1 + a) 已在 Draft physical block pool
            # 中，无前序欠写。
            missing_kv_tokens = ()
            start_pos = seq.start_pos + 1 + num_accepted_tokens
        else:
            # Verify 全接受：仅欠上轮吐出后未再前向的末位草稿 d_{k-1}（若被更早的 EOS
            # 截断则无须补写）。
            is_last_draft_committed = eos_pos is None or eos_pos == num_prev_draft_tokens
            missing_kv_tokens = (seq.token_ids[-1],) if is_last_draft_committed else ()
            start_pos = seq.start_pos + num_prev_draft_tokens

        # 2. 按是否继续提议统一组装最终输入与采样数（sampled_token_ids[-1] 恒为本步
        # Target 产出的末位新 Token：首 Token / Correction / Bonus）
        if next_draft_limit > 0:
            token_ids: Sequence[int] = (*missing_kv_tokens, sampled_token_ids[-1])
            num_sampled_tokens = 1
        elif should_populate_prefix_cache and missing_kv_tokens:
            # 本步后不再提议，但启用 prefix caching 时仍须补写已提交的欠写区间，保证双
            # 池 cached block 的 K/V 一致。
            token_ids = missing_kv_tokens
            num_sampled_tokens = 0
        else:
            return None

        return SeqInput(
            seq.batch_slot_idx,
            token_ids,
            start_pos,
            num_sampled_tokens=num_sampled_tokens,
        )

    def _plan_step0(
        self,
        seq_inputs: Sequence[SeqInput],
        sampled_token_ids_by_sampled_seq: Sequence[Sequence[int]],
        max_draft_tokens_by_sampled_seq: Sequence[int],
        *,
        eos_token_id: int | None,
        should_populate_prefix_cache: bool,
    ) -> _Step0Plan:
        """从本步 Target 输入与采样结果推导 Draft Step 0 计划（1-Token 置前以命中 Full
        Decode CUDA Graph）。"""
        num_sampled_seqs = len(sampled_token_ids_by_sampled_seq)
        # [num_single_token_seqs]，每项 len(token_ids) == 1，置前以最大化 num_decode_seqs
        single_token_seq_inputs: list[SeqInput] = []
        # [num_multi_token_seqs]，每项 len(token_ids) > 1
        multi_token_seq_inputs: list[SeqInput] = []
        # batch_slot_idx -> sampled_seq_idx（仅含 Step 0 需采样 d_0 的序列）
        sampled_seq_idx_by_batch_slot: dict[int, int] = {}
        # [num_sampled_seqs]，各待采样序列下一轮实际允许新提的草稿上限
        next_draft_limits: list[int] = [0] * num_sampled_seqs

        sampled_seq_idx = 0
        for seq in seq_inputs:
            # Prefill / 抢占重算的中间 chunk（Target 未采样）：Draft 同步前向写入
            # 相同区间的 KV（不采样），保持双池 KV 进度与 prefix cache 满块严格一致。
            if seq.num_sampled_tokens == 0:
                step0_chunk = SeqInput(
                    seq.batch_slot_idx,
                    seq.token_ids,
                    seq.start_pos,
                    num_sampled_tokens=0,
                )
                if len(seq.token_ids) == 1:
                    single_token_seq_inputs.append(step0_chunk)
                else:
                    multi_token_seq_inputs.append(step0_chunk)
                continue

            sampled_token_ids = sampled_token_ids_by_sampled_seq[sampled_seq_idx]
            eos_pos = (
                next(
                    (
                        pos
                        for pos, tok in enumerate(sampled_token_ids)
                        if tok == eos_token_id
                    ),
                    None,
                )
                if eos_token_id is not None
                else None
            )
            next_draft_limit = (
                0
                if eos_pos is not None
                else min(
                    self.num_speculative_tokens,
                    max(0, max_draft_tokens_by_sampled_seq[sampled_seq_idx]),
                )
            )
            next_draft_limits[sampled_seq_idx] = next_draft_limit

            step0_seq = self._build_sampled_step0_seq_input(
                seq,
                sampled_token_ids,
                next_draft_limit=next_draft_limit,
                eos_pos=eos_pos,
                should_populate_prefix_cache=should_populate_prefix_cache,
            )
            if step0_seq is not None:
                if step0_seq.num_sampled_tokens == 1:
                    sampled_seq_idx_by_batch_slot[step0_seq.batch_slot_idx] = (
                        sampled_seq_idx
                    )
                if len(step0_seq.token_ids) == 1:
                    single_token_seq_inputs.append(step0_seq)
                else:
                    multi_token_seq_inputs.append(step0_seq)
            sampled_seq_idx += 1

        return _Step0Plan(
            seq_inputs=[*single_token_seq_inputs, *multi_token_seq_inputs],
            sampled_seq_idx_by_batch_slot=sampled_seq_idx_by_batch_slot,
            next_draft_limits=next_draft_limits,
        )

    def _run_decode_steps(
        self,
        active: list[_ActiveDraftSeq],
        drafts: list[list[int]],
        next_draft_limits: Sequence[int],
        *,
        eos_token_id: int | None,
    ) -> tuple[float, float, int]:
        """执行至多 K - 1 步纯 1-Token Decode 续步，返回 (model_ms, prepare_ms,
        num_steps)。"""
        model_ms = 0.0
        prepare_ms = 0.0
        num_steps = 0

        # 续步全为纯 1-Token Decode，无需额外 block table diff（lookahead 块已就位）。
        while active:
            step_inputs = [
                SeqInput(
                    entry.batch_slot_idx,
                    (entry.last_token_id,),
                    entry.next_pos,
                    num_sampled_tokens=1,
                )
                for entry in active
            ]
            step_out = self.runner.execute_model(step_inputs)
            model_ms += step_out.model_ms
            prepare_ms += step_out.prepare_ms
            num_steps += 1

            next_active: list[_ActiveDraftSeq] = []
            for entry, draft_tok in zip(active, step_out.next_tokens):
                owner_seq_idx = entry.sampled_seq_idx
                drafts[owner_seq_idx].append(draft_tok)
                is_eos = eos_token_id is not None and draft_tok == eos_token_id
                if (
                    not is_eos
                    and len(drafts[owner_seq_idx]) < next_draft_limits[owner_seq_idx]
                ):
                    next_active.append(
                        _ActiveDraftSeq(
                            sampled_seq_idx=owner_seq_idx,
                            batch_slot_idx=entry.batch_slot_idx,
                            next_pos=entry.next_pos + 1,
                            last_token_id=draft_tok,
                        )
                    )
            active = next_active

        return model_ms, prepare_ms, num_steps

    @torch.inference_mode()
    def propose(
        self,
        seq_inputs: Sequence[SeqInput],
        sampled_token_ids_by_sampled_seq: Sequence[Sequence[int]],
        *,
        max_draft_tokens_by_sampled_seq: Sequence[int],
        block_table_update: BlockTableUpdate | None = None,
        eos_token_id: int | None = None,
        should_populate_prefix_cache: bool = False,
    ) -> DraftProposalOutput:
        """同步 Target block table diff，执行 Step 0 追平与至多 K - 1 步纯 1-Token 提议。

        Step 0 构造规则（按 Target 每条 seq 形态直接推导，零状态追踪）：
        - num_sampled_tokens == 0（Prefill / 重算中间块）：送入 seq.token_ids @ start_pos
          （num_sampled_tokens=0），保持 Draft KV 同步；
        - num_sampled_tokens == 1（Prefill / 重算尾块或 1-Token Decode）：需提议时送入
          [*seq.token_ids, t_0] @ start_pos（采样 d_0）；无需提议但启用 prefix caching
          时送入 seq.token_ids @ start_pos（num_sampled_tokens=0）；
        - num_sampled_tokens == 1 + k（k >= 1，Verify，Draft 已有 [0, start_pos + k)）：
          - 部分接受 a < k：需提议时送入 (corr,) @ start_pos + 1 + a（1 Token 命中 Full
            Decode CUDA Graph）；无需提议则跳过；
          - 全接受 a == k：需提议时送入 (d_{k-1}, bonus) @ start_pos + k；无需提议且启用
            prefix caching 且 d_{k-1} 已提交时送入 (d_{k-1},) @ start_pos + k 补齐末位。
        """
        num_sampled_seqs = sum(1 for seq in seq_inputs if seq.num_sampled_tokens > 0)
        if (
            len(sampled_token_ids_by_sampled_seq) != num_sampled_seqs
            or len(max_draft_tokens_by_sampled_seq) != num_sampled_seqs
        ):
            raise ValueError(
                "sampled_token_ids_by_sampled_seq / max_draft_tokens_by_sampled_seq "
                "长度须与待采样序列数一致"
            )

        plan = self._plan_step0(
            seq_inputs,
            sampled_token_ids_by_sampled_seq,
            max_draft_tokens_by_sampled_seq,
            eos_token_id=eos_token_id,
            should_populate_prefix_cache=should_populate_prefix_cache,
        )
        # 先统一在 Host 侧消费同源 block table 增量 diff（零 H2D），保证即使空步跳过前向
        # 也能与 Target 块表严格一致；若本步执行 Step 0，则在 execute_model 内一并 H2D。
        if block_table_update is not None:
            self.runner.apply_block_table_updates(block_table_update)

        # drafts: [num_sampled_seqs, 0..K]
        drafts: list[list[int]] = [[] for _ in range(num_sampled_seqs)]
        # 当本步无中间 Prefill chunk、全部待采样序列均不再提草稿（遇 EOS 或剩余输出额度
        # <= 1），且无需为 prefix caching 补写欠写 KV（未启用或无欠写前序）时跳过前向。
        if not plan.seq_inputs:
            return DraftProposalOutput(
                draft_tokens_by_sampled_seq=tuple(() for _ in range(num_sampled_seqs)),
                draft_model_ms=0.0,
                draft_prepare_ms=0.0,
                num_forward_steps=0,
            )

        # 执行 Draft Step 0（同步补齐欠写 KV、H2D 刷入脏 block table，并为需提议序列采样
        # 首个草稿 d_0）。
        step0_out = self.runner.execute_model(plan.seq_inputs)

        # plan.seq_inputs 经 1-Token 置前重排且混有 num_sampled_tokens == 0 的纯写 KV
        # 项：按序消费 step0_out.next_tokens，借 batch_slot_idx 映射回原始
        # sampled_seq_idx 写入 drafts，并筛选未遇 EOS 且未达上限的序列进入后续 1-Token
        # 续步循环。
        active: list[_ActiveDraftSeq] = []
        token_iter = iter(step0_out.next_tokens)
        for step0_seq in plan.seq_inputs:
            if step0_seq.num_sampled_tokens == 0:
                continue
            owner_seq_idx = plan.sampled_seq_idx_by_batch_slot[step0_seq.batch_slot_idx]
            draft_tok = next(token_iter)
            drafts[owner_seq_idx].append(draft_tok)
            is_eos = eos_token_id is not None and draft_tok == eos_token_id
            if (
                not is_eos
                and len(drafts[owner_seq_idx]) < plan.next_draft_limits[owner_seq_idx]
            ):
                active.append(
                    _ActiveDraftSeq(
                        sampled_seq_idx=owner_seq_idx,
                        batch_slot_idx=step0_seq.batch_slot_idx,
                        next_pos=step0_seq.start_pos + len(step0_seq.token_ids),
                        last_token_id=draft_tok,
                    )
                )

        decode_model_ms, decode_prepare_ms, decode_steps = self._run_decode_steps(
            active,
            drafts,
            plan.next_draft_limits,
            eos_token_id=eos_token_id,
        )
        return DraftProposalOutput(
            draft_tokens_by_sampled_seq=tuple(tuple(seq) for seq in drafts),
            draft_model_ms=step0_out.model_ms + decode_model_ms,
            draft_prepare_ms=step0_out.prepare_ms + decode_prepare_ms,
            num_forward_steps=1 + decode_steps,
        )


__all__ = [
    "DraftModelProposer",
    "DraftProposalOutput",
]
