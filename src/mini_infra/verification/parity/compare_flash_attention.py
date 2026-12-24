"""eager 与 flash attention backend 的 Kernel 级与真实模型级数值对齐验证。

入口：mini-infra verify flash-attention。

1. Kernel 级：以真实模型的 head 配置分别验证 Dense 与 Paged 两条算子通路，Reference 均为
   float32 升维后的
   对应 eager backend（显式物化 Score，无 SDPA）：
   - Dense 通路：K/V 取 transpose 视图覆盖非连续布局，覆盖 Full Prefill、非整 Tile 长度、Q
     < K 的 Chunked Prefill、
     左 Padding Chunk Batch（含有效历史前缀 + 中间 Padding 空洞）、左 Padding Prefill
     Batch 与 Dense Decode，只比较有效 Query 行；
   - Paged 通路：覆盖非连续物理块寻址下的 Varlen Prefill、异构 Chunked Prefill、小
     block_size、
     Split-KV / 大并发 Decode 以及 P+D 混批内部分流（前缀 Split-KV / GQA Decode + 后缀
     Varlen Flash）。
2. 模型级：同一模型、同一负载分别以 eager / flash backend 运行 Lockstep（dense-kv-cache +
   fixed-batching，
   逐步 Logits）、Paged chunked-prefill 与 Paged ragged-batch（首 Token Logits），校验输出
   Logits 有限性、
   Greedy Token 与 Logits 误差。
"""

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, NamedTuple

import torch

from mini_infra.core import (
    ChunkedPrefillConfig,
    DenseCacheConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
)
from mini_infra.engine import (
    BatchingMethod,
    EngineConfig,
    GenerationResult,
)
from mini_infra.entrypoints import GenerationOptions, generate
from mini_infra.model import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    ModelConfig,
    Qwen3Config,
    RawAttentionMetadata,
    get_attn_backend,
)
from mini_infra.model.legacy import (
    RawDenseAttentionMetadata,
    get_dense_attn_backend,
)
from mini_infra.verification.numerics import (
    are_tensors_finite,
    first_token_logit_errors,
    is_model_parity_passed,
    logits_abs_error,
    resolve_logits_atol,
)
from mini_infra.verification.parity._common import (
    build_environment,
    dump_json,
    prepare_cuda_model_config,
)
from mini_infra.worker import WorkerResourcePool

DEFAULT_PROMPTS = [
    "用一句话解释 FlashAttention。",
    "请简要说明为什么 Online Softmax 不需要保存完整的 Attention 矩阵。" * 6,
    "Explain prefill and decode in one short sentence.",
]

# Kernel 级输出最大绝对误差阈值（相对 float32 eager Reference；16 位阈值覆盖输出本身的舍入
# 误差）
_KERNEL_ATOL_BY_DTYPE = {
    torch.float32: 1e-5,
    torch.bfloat16: 3e-2,
}


class _Unpadded(NamedTuple):
    """无 Padding 掩码规格：attention_mask 全 True。"""

    batch_size: int

    def build_mask(
        self, query_len: int, kv_len: int, device: torch.device
    ) -> torch.Tensor:
        return torch.ones((self.batch_size, kv_len), dtype=torch.bool, device=device)


class _LeftPad(NamedTuple):
    """左侧连续 Padding 规格（Full Prefill / Dense Decode）：attention_mask = positions >=
    pad_lens。"""

    pad_lens: tuple[int, ...]

    @property
    def batch_size(self) -> int:
        return len(self.pad_lens)

    def build_mask(
        self, query_len: int, kv_len: int, device: torch.device
    ) -> torch.Tensor:
        key_positions = torch.arange(kv_len, device=device).unsqueeze(0)
        pad_lens = torch.tensor(self.pad_lens, dtype=torch.long, device=device)
        return key_positions >= pad_lens.unsqueeze(1)


class _ChunkSpans(NamedTuple):
    """Chunked Prefill 两段式掩码规格：每行 (history_valid_len, query_left_pad)。

    历史区 [0, past_len) 前 history_valid_len 位有效、尾位（未写满块 / null block）屏蔽；
    当前区 [past_len, kv_len) 左侧 query_left_pad 位屏蔽（构造中间 Padding 空洞）。
    """

    spans: tuple[tuple[int, int], ...]

    @property
    def batch_size(self) -> int:
        return len(self.spans)

    def build_mask(
        self, query_len: int, kv_len: int, device: torch.device
    ) -> torch.Tensor:
        past_len = kv_len - query_len
        history_positions = torch.arange(past_len, device=device).unsqueeze(0)
        query_positions = torch.arange(query_len, device=device).unsqueeze(0)
        spans = torch.tensor(self.spans, dtype=torch.long, device=device)
        history_valid = history_positions < spans[:, 0:1]
        query_valid = query_positions >= spans[:, 1:2]
        return torch.cat((history_valid, query_valid), dim=1)


_MaskSpec = _Unpadded | _LeftPad | _ChunkSpans


@dataclass(frozen=True)
class _KernelCase:
    """单个稠密 Kernel 对齐用例：由封闭联合类型 mask_spec 唯一指定掩码几何。"""

    name: str
    query_len: int
    kv_len: int
    mask_spec: _MaskSpec

    @property
    def batch_size(self) -> int:
        return self.mask_spec.batch_size

    @property
    def past_len(self) -> int:
        return self.kv_len - self.query_len

    def build_mask(self, device: torch.device) -> torch.Tensor:
        """在指定设备上构造当前用例的 attention_mask。"""
        return self.mask_spec.build_mask(self.query_len, self.kv_len, device)


_KERNEL_CASES: tuple[_KernelCase, ...] = (
    _KernelCase("full-prefill", 128, 128, _Unpadded(1)),
    _KernelCase("non-tile-full-prefill", 257, 257, _Unpadded(2)),
    _KernelCase("chunked-prefill", 64, 320, _Unpadded(2)),
    # 同批覆盖：完整历史+完整 chunk、完整历史+当前 chunk 左 padding（对齐
    # compare_attention.py）、
    # 部分历史尾空洞+chunk 左 padding、零历史新入场请求+chunk 左 padding。
    _KernelCase(
        "left-padded-chunk-batch",
        64,
        320,
        _ChunkSpans(((256, 0), (256, 11), (180, 20), (0, 34))),
    ),
    _KernelCase("left-padded-prefill-batch", 200, 200, _LeftPad((0, 70, 150))),
    _KernelCase("decode", 1, 1025, _LeftPad((0, 3, 500, 1000))),
)


@dataclass(frozen=True)
class _PagedKernelCase:
    """单个 Paged Attention Kernel 对齐用例（覆盖 Varlen Prefill / 异构 Chunked Prefill /
    Split-KV Decode）。"""

    name: str
    query_lens: tuple[int, ...]
    context_lens: tuple[int, ...]
    block_size: int


_PAGED_KERNEL_CASES: tuple[_PagedKernelCase, ...] = (
    _PagedKernelCase("paged-varlen-prefill", (128, 37), (128, 37), 16),
    _PagedKernelCase(
        "paged-chunked-hetero",
        (64, 19, 48),
        (320, 19, 200),
        16,
    ),
    _PagedKernelCase("paged-chunked-small-block", (33, 12), (105, 12), 3),
    _PagedKernelCase(
        "paged-decode-split-kv",
        (1, 1, 1, 1),
        (1024, 1021, 525, 25),
        16,
    ),
    _PagedKernelCase(
        "paged-decode-large-batch",
        (1,) * 16,
        tuple(64 + seq_idx * 17 for seq_idx in range(16)),
        8,
    ),
    _PagedKernelCase(
        "paged-mixed-split-kv-varlen",
        (1, 1, 1, 65, 19),
        (1024, 525, 25, 193, 19),
        16,
    ),
    _PagedKernelCase(
        "paged-mixed-decode-and-chunk",
        (*(1,) * 12, 48, 1, 17),
        (*(64 + seq_idx * 13 for seq_idx in range(12)), 144, 33, 17),
        8,
    ),
)


def _record_kernel_case(
    *,
    name: str,
    batch_size: int,
    query_len: int,
    kv_len: int,
    causal_offset: int,
    candidate: torch.Tensor,
    difference: torch.Tensor,
) -> dict[str, Any]:
    """汇总单个 Kernel 对齐用例的有限性与误差指标并打印对照行。"""
    row: dict[str, Any] = {
        "name": name,
        "batch_size": batch_size,
        "query_len": query_len,
        "kv_len": kv_len,
        "causal_offset": causal_offset,
        "is_finite": bool(torch.isfinite(candidate).all().item()),
        "max_abs_error": difference.max().item(),
        "mean_abs_error": difference.mean().item(),
    }
    print(
        "Kernel %-26s | Q=%4d K=%5d B=%d | 最大误差=%.3e | 平均误差=%.3e"
        % (
            name,
            query_len,
            kv_len,
            batch_size,
            row["max_abs_error"],
            row["mean_abs_error"],
        )
    )
    return row


def _run_dense_kernel_cases(
    config: Qwen3Config,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator,
) -> list[dict[str, Any]]:
    """逐用例比较 Dense flash backend 与 float32 Dense eager Reference 的输出误差。"""
    eager = get_dense_attn_backend("eager")
    flash = get_dense_attn_backend("flash")
    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    head_dim = config.head_dim
    scaling = head_dim**-0.5
    rows: list[dict[str, Any]] = []

    for case in _KERNEL_CASES:
        batch_size = case.batch_size
        # query: [batch_size, num_heads, query_len, head_dim], contiguous
        query = torch.randn(
            (batch_size, num_heads, case.query_len, head_dim),
            dtype=dtype,
            device=device,
            generator=generator,
        )
        # key / value: [batch_size, kv_len, num_kv_heads, head_dim] -> transpose(1, 2) 非
        # 连续视图（同 Paged gather 布局）
        key, value = (
            torch.randn(
                (batch_size, case.kv_len, num_kv_heads, head_dim),
                dtype=dtype,
                device=device,
                generator=generator,
            ).transpose(1, 2)
            for _ in range(2)
        )
        attention_mask = case.build_mask(device)

        raw_attn_metadata = RawDenseAttentionMetadata(
            attention_mask=attention_mask,
            past_len=case.past_len,
        )
        reference = eager.forward(
            query.float(),
            key.float(),
            value.float(),
            eager.get_builder_cls()(torch.float32).build(raw_attn_metadata),
            scaling,
        )
        candidate = flash.forward(
            query,
            key,
            value,
            flash.get_builder_cls()(dtype).build(raw_attn_metadata),
            scaling,
        )
        # 只比较有效 Query 行：[batch_size, query_len, num_heads * head_dim] 中当前步有效
        # 行
        is_query_valid = attention_mask[:, case.past_len :]
        difference = (candidate.float() - reference).abs()[is_query_valid]
        rows.append(
            _record_kernel_case(
                name=case.name,
                batch_size=batch_size,
                query_len=case.query_len,
                kv_len=case.kv_len,
                causal_offset=case.past_len,
                candidate=candidate,
                difference=difference,
            )
        )
    return rows


def _run_paged_kernel_cases(
    config: Qwen3Config,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator,
) -> list[dict[str, Any]]:
    """逐用例比较主干 flash backend 与 float32 eager backend 的输出误差。"""
    eager = get_attn_backend("eager")
    flash = get_attn_backend("flash")
    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    head_dim = config.head_dim
    scaling = head_dim**-0.5
    rows: list[dict[str, Any]] = []

    for case in _PAGED_KERNEL_CASES:
        num_seqs = len(case.query_lens)
        num_tokens = sum(case.query_lens)
        max_query_len = max(case.query_lens)
        num_decode_seqs = 0
        for q_len in case.query_lens:
            if q_len != 1:
                break
            num_decode_seqs += 1
        blocks_per_seq = [
            (ctx_len + case.block_size - 1) // case.block_size
            for ctx_len in case.context_lens
        ]
        max_blocks = max(blocks_per_seq)
        # block 0 留作 null block，其余按逆序跳块分配覆盖非连续物理块寻址
        total_blocks = sum(blocks_per_seq) + 1
        perm = list(range(total_blocks - 1, 0, -1))
        cursor = 0
        table_rows: list[list[int]] = []
        for count in blocks_per_seq:
            seq_blocks = perm[cursor : cursor + count]
            cursor += count
            table_rows.append(seq_blocks + [0] * (max_blocks - count))

        query = torch.randn(
            (num_tokens, num_heads, head_dim),
            dtype=dtype,
            device=device,
            generator=generator,
        )
        key, value = (
            torch.randn(
                (num_tokens, num_kv_heads, head_dim),
                dtype=dtype,
                device=device,
                generator=generator,
            )
            for _ in range(2)
        )
        key_pool, value_pool = (
            torch.randn(
                (total_blocks, case.block_size, num_kv_heads, head_dim),
                dtype=dtype,
                device=device,
                generator=generator,
            )
            for _ in range(2)
        )
        # null block 置 0（与 PagedBlockCache 不变量一致）
        key_pool[0].zero_()
        value_pool[0].zero_()

        slot_indices: list[int] = []
        for seq_idx, (q_len, ctx_len) in enumerate(
            zip(case.query_lens, case.context_lens)
        ):
            start_pos = ctx_len - q_len
            seq_blocks = table_rows[seq_idx]
            for offset in range(q_len):
                pos = start_pos + offset
                slot_indices.append(
                    seq_blocks[pos // case.block_size] * case.block_size
                    + pos % case.block_size
                )

        slot_mapping = torch.tensor(slot_indices, dtype=torch.long, device=device)
        query_start_loc = torch.tensor(
            list(accumulate(case.query_lens, initial=0)),
            dtype=torch.long,
            device=device,
        )
        block_tables = torch.tensor(table_rows, dtype=torch.long, device=device)
        context_lens = torch.tensor(case.context_lens, dtype=torch.long, device=device)

        raw_attn_metadata = RawAttentionMetadata(
            slot_mapping=slot_mapping,
            query_start_loc=query_start_loc,
            block_tables=block_tables,
            context_lens=context_lens,
            max_query_len=max_query_len,
            num_decode_seqs=num_decode_seqs,
        )
        reference = eager.forward(
            query.float(),
            key.float(),
            value.float(),
            (
                key_pool.to(dtype=torch.float32, copy=True),
                value_pool.to(dtype=torch.float32, copy=True),
            ),
            eager.get_builder_cls()(case.block_size, torch.float32).build(
                raw_attn_metadata
            ),
            scaling,
        )
        candidate = flash.forward(
            query,
            key,
            value,
            (key_pool.clone(), value_pool.clone()),
            flash.get_builder_cls()(case.block_size, dtype).build(raw_attn_metadata),
            scaling,
        )
        difference = (candidate.float() - reference).abs()
        rows.append(
            _record_kernel_case(
                name=case.name,
                batch_size=num_seqs,
                query_len=max_query_len,
                kv_len=max(case.context_lens),
                causal_offset=0,
                candidate=candidate,
                difference=difference,
            )
        )
    return rows


@torch.inference_mode()
def run_kernel_cases(
    config: Qwen3Config, device: torch.device, dtype: torch.dtype
) -> list[dict[str, Any]]:
    """逐用例比较 Dense 与 Paged flash backend 相对 float32 eager Reference 的输出
    误差。"""
    generator = torch.Generator(device=device).manual_seed(0)
    return [
        *_run_dense_kernel_cases(config, device, dtype, generator),
        *_run_paged_kernel_cases(config, device, dtype, generator),
    ]


def _summarize_result_logits(
    reference: GenerationResult,
    candidate: GenerationResult,
) -> tuple[str, bool, float, float]:
    """返回两次运行捕获 Logits 的 (范围标签, 全部有限, 首步最大误差, 全范围最大误差)。"""
    assert reference.first_token_logits is not None
    assert candidate.first_token_logits is not None
    first_token_error = max(first_token_logit_errors(reference, candidate).values())
    if reference.trace.logits_trace is not None:
        assert candidate.trace.logits_trace is not None
        is_finite = are_tensors_finite(
            (*reference.trace.logits_trace, *candidate.trace.logits_trace)
        )
        all_steps_error = max(
            logits_abs_error(ref, cand)[0]
            for ref, cand in zip(
                reference.trace.logits_trace, candidate.trace.logits_trace
            )
        )
        return "all-steps", is_finite, first_token_error, all_steps_error
    is_finite = are_tensors_finite(
        (*reference.first_token_logits, *candidate.first_token_logits)
    )
    return "first-token", is_finite, first_token_error, first_token_error


@torch.inference_mode()
def run_compare_flash_attention_model(
    model_config: ModelConfig,
    device: torch.device | str,
    sequences: Sequence[Sequence[int]],
    max_new_tokens: int,
    eos_token_id: int | None = None,
    token_budget: int = 32,
    block_size: int = 16,
    max_running_requests: int = 4,
    *,
    resource_pool: WorkerResourcePool | None = None,
) -> list[dict[str, Any]]:
    """同一负载分别以 eager / flash backend 运行三种引擎配置，返回逐配置的 Token 一致性与
    Logits 误差。"""
    scheduler_config = SchedulerConfig(max_running_requests=max_running_requests)
    pool_ctx = (
        nullcontext(resource_pool) if resource_pool is not None else WorkerResourcePool()
    )
    rows = []
    prompt_list = list(sequences)
    with pool_ctx as pool:
        first_token_options = GenerationOptions(
            eos_token_id=eos_token_id,
            stop_on_eos=False,
            logits_capture="first-token",
        )
        targets: tuple[tuple[EngineConfig, GenerationOptions], ...] = (
            (
                EngineConfig(DenseCacheConfig(), batching_method=BatchingMethod.FIXED),
                GenerationOptions(
                    eos_token_id=eos_token_id,
                    stop_on_eos=False,
                    logits_capture="all-steps",
                ),
            ),
            (
                EngineConfig(
                    PagedCacheConfig(block_size=block_size),
                    batching_method=BatchingMethod.CONTINUOUS,
                    scheduler_config=scheduler_config.with_batching_policy(
                        ChunkedPrefillConfig(token_budget)
                    ),
                ),
                first_token_options,
            ),
            (
                EngineConfig(
                    PagedCacheConfig(block_size=block_size),
                    batching_method=BatchingMethod.CONTINUOUS,
                    scheduler_config=scheduler_config.with_batching_policy(
                        RaggedBatchConfig(token_budget)
                    ),
                ),
                first_token_options,
            ),
        )

        for eager_config, options in targets:
            eager_result = generate(
                eager_config,
                model_config,
                device,
                prompt_list,
                max_new_tokens,
                options=options,
                resource_pool=pool,
            )
            flash_result = generate(
                eager_config.with_attention_backend("flash"),
                model_config,
                device,
                prompt_list,
                max_new_tokens,
                options=options,
                resource_pool=pool,
            )
            (
                logits_scope,
                is_logits_finite,
                max_first_token_logit_error,
                max_logit_error,
            ) = _summarize_result_logits(eager_result, flash_result)
            eager_token_ids = [s.token_ids for s in eager_result.sequences]
            flash_token_ids = [s.token_ids for s in flash_result.sequences]
            row = {
                "engine_config": str(eager_config),
                "tokens_match": eager_token_ids == flash_token_ids,
                "is_logits_finite": is_logits_finite,
                "logits_scope": logits_scope,
                "max_first_token_logit_error": max_first_token_logit_error,
                "max_logit_error": max_logit_error,
                "eager_token_ids": eager_token_ids,
                "flash_token_ids": flash_token_ids,
                "eager_e2e_model_ms": eager_result.metrics.e2e_model_ms,
                "flash_e2e_model_ms": flash_result.metrics.e2e_model_ms,
            }
            rows.append(row)
            print(
                "模型 [%s] | 有限=%s | Token 一致=%s | 首 Token 误差=%.3e | %s 最大误差=%.3e"
                % (
                    row["engine_config"],
                    is_logits_finite,
                    row["tokens_match"],
                    max_first_token_logit_error,
                    logits_scope,
                    max_logit_error,
                )
            )
    return rows


def execute_compare_flash_attention(
    model: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_MODEL_REVISION,
    prompts: Sequence[str] | None = None,
    max_new_tokens: int = 8,
    token_budget: int = 32,
    block_size: int = 16,
    max_running_requests: int = 4,
    dtype: str = "float32",
    logits_atol: float | None = None,
    output: str | None = None,
) -> int:
    """运行 eager 与 flash attention backend 对齐验证，返回退出码（0 成功，1 失败）。

    Kernel 级在任意 dtype 下均校验输出有限且最大误差 <= dtype 阈值；
    模型级在 float32 下校验 Logits 有限、Greedy Token 100% 一致且逐步最大误差 <=
    logits_atol（默认 1e-4），
    在 bfloat16 下校验捕获 Logits 全部有限且同输入的首 Token Logits 最大误差 <=
    logits_atol（默认 1.0）。
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens 必须大于 0")
    if max_running_requests < 1:
        raise ValueError("max_running_requests 必须大于 0")
    if token_budget < max_running_requests:
        raise ValueError("token_budget 不能小于 max_running_requests")
    if block_size < 1:
        raise ValueError("block_size 必须大于 0")
    resolved_atol = resolve_logits_atol(dtype, logits_atol)

    device, model_directory, tokenizer, model_config = prepare_cuda_model_config(
        model, revision, dtype
    )
    qwen_config = Qwen3Config.from_model_directory(model_directory)
    model_dtype = model_config.torch_dtype
    assert model_dtype is not None
    prompts_to_use = list(prompts) if prompts is not None else DEFAULT_PROMPTS
    sequences = [tokenizer.encode_chat_prompt(prompt) for prompt in prompts_to_use]
    environment = build_environment(
        device,
        model=model,
        revision=revision,
        dtype=dtype,
        prompt_lens=[len(s) for s in sequences],
        max_new_tokens=max_new_tokens,
        token_budget=token_budget,
        block_size=block_size,
        max_running_requests=max_running_requests,
        logits_atol=resolved_atol,
        decoding="greedy, EOS disabled",
        thinking=False,
    )

    kernel_rows = run_kernel_cases(qwen_config, device, model_dtype)
    kernel_atol = _KERNEL_ATOL_BY_DTYPE[model_dtype]
    is_kernel_ok = all(
        row["is_finite"] and row["max_abs_error"] <= kernel_atol for row in kernel_rows
    )
    model_rows = run_compare_flash_attention_model(
        model_config,
        device,
        sequences,
        max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        token_budget=token_budget,
        block_size=block_size,
        max_running_requests=max_running_requests,
    )
    is_model_ok = all(
        is_model_parity_passed(
            dtype=model_dtype,
            is_tokens_matched=row["tokens_match"],
            max_first_token_logit_error=row["max_first_token_logit_error"],
            max_all_steps_logit_error=row["max_logit_error"],
            is_logits_finite=row["is_logits_finite"],
            logits_atol=resolved_atol,
        )
        for row in model_rows
    )

    print("Kernel 级对齐（阈值 %.0e）: %s" % (kernel_atol, is_kernel_ok))
    print("模型级对齐（阈值 %.6g）: %s" % (resolved_atol, is_model_ok))
    if output:
        dump_json(
            output,
            {
                "environment": environment,
                "result": {"kernel": kernel_rows, "model": model_rows},
            },
        )
    if not (is_kernel_ok and is_model_ok):
        print("FlashAttention 正确性检查失败")
        return 1
    return 0


__all__ = [
    "DEFAULT_PROMPTS",
    "execute_compare_flash_attention",
    "run_compare_flash_attention_model",
    "run_kernel_cases",
]
