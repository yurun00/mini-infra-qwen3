"""Flash attention backend：消费扁平变长 Query 与 physical block pool 的 Triton Varlen /
Split-KV Kernel（inference-only）。

直接按 query_start_loc + block_tables + context_lens 间接寻址 physical block pool，全程零
gather 拷贝，
并按前导单 Token 序列数 num_decode_seqs 在算子内零拷贝分流（P+D 混批同时命中两条最优通
路）：
- Decode 前缀（0 .. num_decode_seqs - 1）：走 GQA 头折叠（同组 Query head 共享一次 KV 块读
  取）+ 自适应
  Split-KV 二阶段 Log-Sum-Exp 归约，就地写入 output[:num_decode_seqs]；
- Varlen 后缀（num_decode_seqs .. num_seqs - 1）：走 Paged Varlen FlashAttention Kernel，
  直接消费 query_start_loc[num_decode_seqs:] 就地写入 output[num_decode_seqs:]（零偏移拷
  贝）。
"""

import math
from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only 环境不要求安装 Triton。
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

from mini_infra.model.attention.backend import (
    AttentionBackend,
    AttentionMetadata,
    AttentionMetadataBuilder,
    PagedKVPool,
    RawAttentionMetadata,
    validate_attention_out,
    write_kv_to_paged_pool,
)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _require_triton() -> None:
    """确认当前环境已安装 Triton；缺失时给出明确安装指引而非 ModuleNotFoundError。"""
    if triton is None:
        raise RuntimeError(
            "FlashAttention backend 需要安装 Triton（pip install -e '.[flash]'）"
        )


if triton is not None:

    @triton.jit
    def _paged_flash_varlen_kernel(
        query,
        key_pool,
        value_pool,
        query_start_loc,
        block_tables,
        context_lens,
        output,
        stride_qt,
        stride_qh,
        stride_kv_b,
        stride_kv_o,
        stride_kv_h,
        stride_bt_s,
        stride_ot,
        stride_oh,
        block_size,
        softmax_scale_log2,
        NUM_KV_GROUPS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Paged Varlen FlashAttention Kernel（Grid: (num_q_blocks, num_heads, num_seqs)；
        覆盖 Full / Chunked Prefill / 混批）。"""
        query_block_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        seq_idx = tl.program_id(2)
        # 原生 GQA：同组 Query head 共享同一个 KV head。
        kv_head_idx = head_idx // NUM_KV_GROUPS

        q_start = tl.load(query_start_loc + seq_idx).to(tl.int32)
        q_end = tl.load(query_start_loc + seq_idx + 1).to(tl.int32)
        q_len = q_end - q_start
        # Grid 按 batch 内 max_query_len 切分，短请求超出自身 q_len 的 Tile 直接早退。
        if query_block_idx * BLOCK_M >= q_len:
            return

        context_len = tl.load(context_lens + seq_idx).to(tl.int32)
        # 本步局部 Query 第 0 行在整条序列中的全局位置（Full Prefill 为 0，Chunked Prefill
        # 为历史长度）。
        causal_offset = context_len - q_len

        query_offsets = query_block_idx * BLOCK_M + tl.arange(0, BLOCK_M)
        dim_offsets = tl.arange(0, HEAD_DIM)
        is_query_in_bounds = query_offsets < q_len

        query_token_indices = (q_start + query_offsets).to(tl.int64)
        # query_tile: [BLOCK_M, HEAD_DIM], model_dtype；整个 Key 循环内常驻寄存器 / 共享内
        # 存。
        query_tile = tl.load(
            query
            + query_token_indices[:, None] * stride_qt
            + head_idx * stride_qh
            + dim_offsets[None, :],
            mask=is_query_in_bounds[:, None],
            other=0.0,
        )

        row_max = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        row_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
        accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

        block_table_base = block_tables + seq_idx * stride_bt_s
        # 因果 Tile 跳过：本 Tile 末有效 Query 的可见上限为 causal_offset + min(q_len,
        # (query_block_idx + 1) * BLOCK_M) - 1。
        key_end = causal_offset + tl.minimum(q_len, (query_block_idx + 1) * BLOCK_M)

        for key_start in range(0, key_end, BLOCK_N):
            key_offsets = key_start + tl.arange(0, BLOCK_N)
            is_key_in_bounds = key_offsets < key_end

            # 逻辑位置 -> (logical_block_idx, block_offset) -> 查 block_tables 得
            # physical_block_id。
            logical_block_idx = key_offsets // block_size
            block_offset = (key_offsets % block_size).to(tl.int64)
            physical_block_id = tl.load(
                block_table_base + logical_block_idx,
                mask=is_key_in_bounds,
                other=0,
            ).to(tl.int64)

            # K/V pool 同形状同 stride，共享槽位基址偏移。
            kv_slot_offsets = (
                physical_block_id * stride_kv_b
                + block_offset * stride_kv_o
                + kv_head_idx * stride_kv_h
            )
            # key_tile 以转置形态加载：[HEAD_DIM, BLOCK_N]，供 tl.dot(query_tile,
            # key_tile) 直接得到 Score Tile。
            key_tile = tl.load(
                key_pool + kv_slot_offsets[None, :] + dim_offsets[:, None],
                mask=is_key_in_bounds[None, :],
                other=0.0,
            )
            # scores: [BLOCK_M, BLOCK_N], float32；预乘 log2(e) 以便用 exp2 代替 exp。
            scores = (
                tl.dot(query_tile, key_tile, input_precision=INPUT_PRECISION)
                * softmax_scale_log2
            )
            is_allowed = is_key_in_bounds[None, :] & (
                key_offsets[None, :] <= causal_offset + query_offsets[:, None]
            )
            scores = tl.where(is_allowed, scores, float("-inf"))

            new_row_max = tl.maximum(row_max, tl.max(scores, axis=1))
            safe_row_max = tl.where(new_row_max == float("-inf"), 0.0, new_row_max)
            correction = tl.exp2(row_max - safe_row_max)
            probabilities = tl.exp2(scores - safe_row_max[:, None])
            row_sum = row_sum * correction + tl.sum(probabilities, axis=1)

            # value_tile: [BLOCK_N, HEAD_DIM], model_dtype
            value_tile = tl.load(
                value_pool + kv_slot_offsets[:, None] + dim_offsets[None, :],
                mask=is_key_in_bounds[:, None],
                other=0.0,
            )
            accumulator = accumulator * correction[:, None] + tl.dot(
                probabilities.to(value_tile.dtype),
                value_tile,
                input_precision=INPUT_PRECISION,
            )
            row_max = new_row_max

        safe_row_sum = tl.where(row_sum == 0.0, 1.0, row_sum)
        normalized = accumulator / safe_row_sum[:, None]
        tl.store(
            output
            + query_token_indices[:, None] * stride_ot
            + head_idx * stride_oh
            + dim_offsets[None, :],
            normalized.to(output.dtype.element_ty),
            mask=is_query_in_bounds[:, None],
        )

    @triton.jit
    def _paged_flash_decode_gqa_kernel(
        query,
        key_pool,
        value_pool,
        block_tables,
        context_lens,
        output,
        partial_out,
        partial_lse,
        stride_qs,
        stride_qh,
        stride_kv_b,
        stride_kv_o,
        stride_kv_h,
        stride_bt_s,
        stride_os,
        stride_oh,
        stride_po_s,
        stride_po_h,
        stride_po_k,
        stride_lse_s,
        stride_lse_h,
        block_size,
        split_kv_len,
        softmax_scale_log2,
        NUM_KV_GROUPS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_SPLIT_KV: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Paged Decode GQA 头折叠 Kernel（Grid: (num_seqs, num_kv_heads, num_splits)）。

        每个 program 将共享 kv_head_idx 的 NUM_KV_GROUPS 个 Query head 折叠进 BLOCK_M，
        按 block_tables 从 physical block pool 流式读取负责的 KV 区间并执行 Online Softmax
        （不修改 KV pool）：
        - IS_SPLIT_KV=False：就地写最终结果到 output[seq_idx, head_indices, :]；
        - IS_SPLIT_KV=True：有效分段就地写 float32 分段输出与 base-2 LSE 到 partial_out /
          partial_lse，
          供 _paged_flash_decode_reduce_kernel 合并（超界分段直接早退不写入）。
        """
        seq_idx = tl.program_id(0)
        kv_head_idx = tl.program_id(1)
        split_idx = tl.program_id(2)

        context_len = tl.load(context_lens + seq_idx).to(tl.int32)
        if IS_SPLIT_KV:
            kv_start = split_idx * split_kv_len
            # 短请求不覆盖高编号 split 时直接早退（reduce 阶段用同样条件跳过该 split）。
            if kv_start >= context_len:
                return
            kv_end = tl.minimum(context_len, kv_start + split_kv_len)
        else:
            kv_start = 0
            kv_end = context_len

        # 将同属 kv_head_idx 的 NUM_KV_GROUPS 个 Query head 折叠进 M 维（BLOCK_M >= 16 对
        # 齐 tl.dot）。
        group_offsets = tl.arange(0, BLOCK_M)
        dim_offsets = tl.arange(0, HEAD_DIM)
        is_head_in_bounds = group_offsets < NUM_KV_GROUPS
        head_indices = kv_head_idx * NUM_KV_GROUPS + group_offsets

        query_tile = tl.load(
            query
            + seq_idx * stride_qs
            + head_indices[:, None] * stride_qh
            + dim_offsets[None, :],
            mask=is_head_in_bounds[:, None],
            other=0.0,
        )

        row_max = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        row_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
        accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        block_table_base = block_tables + seq_idx * stride_bt_s

        for key_start in range(kv_start, kv_end, BLOCK_N):
            key_offsets = key_start + tl.arange(0, BLOCK_N)
            is_key_in_bounds = key_offsets < kv_end

            logical_block_idx = key_offsets // block_size
            block_offset = (key_offsets % block_size).to(tl.int64)
            physical_block_id = tl.load(
                block_table_base + logical_block_idx,
                mask=is_key_in_bounds,
                other=0,
            ).to(tl.int64)

            kv_slot_offsets = (
                physical_block_id * stride_kv_b
                + block_offset * stride_kv_o
                + kv_head_idx * stride_kv_h
            )
            key_tile = tl.load(
                key_pool + kv_slot_offsets[None, :] + dim_offsets[:, None],
                mask=is_key_in_bounds[None, :],
                other=0.0,
            )
            scores = (
                tl.dot(query_tile, key_tile, input_precision=INPUT_PRECISION)
                * softmax_scale_log2
            )
            scores = tl.where(is_key_in_bounds[None, :], scores, float("-inf"))

            new_row_max = tl.maximum(row_max, tl.max(scores, axis=1))
            safe_row_max = tl.where(new_row_max == float("-inf"), 0.0, new_row_max)
            correction = tl.exp2(row_max - safe_row_max)
            probabilities = tl.exp2(scores - safe_row_max[:, None])
            row_sum = row_sum * correction + tl.sum(probabilities, axis=1)

            value_tile = tl.load(
                value_pool + kv_slot_offsets[:, None] + dim_offsets[None, :],
                mask=is_key_in_bounds[:, None],
                other=0.0,
            )
            accumulator = accumulator * correction[:, None] + tl.dot(
                probabilities.to(value_tile.dtype),
                value_tile,
                input_precision=INPUT_PRECISION,
            )
            row_max = new_row_max

        normalized = accumulator / row_sum[:, None]
        if IS_SPLIT_KV:
            # 记录以 2 为底的 Log-Sum-Exp（与 exp2 配套），供二阶段 reduce 按权重合并各分
            # 段。
            lse = row_max + tl.log2(row_sum)
            tl.store(
                partial_lse
                + seq_idx * stride_lse_s
                + head_indices * stride_lse_h
                + split_idx,
                lse,
                mask=is_head_in_bounds,
            )
            tl.store(
                partial_out
                + seq_idx * stride_po_s
                + head_indices[:, None] * stride_po_h
                + split_idx * stride_po_k
                + dim_offsets[None, :],
                normalized,
                mask=is_head_in_bounds[:, None],
            )
        else:
            tl.store(
                output
                + seq_idx * stride_os
                + head_indices[:, None] * stride_oh
                + dim_offsets[None, :],
                normalized.to(output.dtype.element_ty),
                mask=is_head_in_bounds[:, None],
            )

    @triton.jit
    def _paged_flash_decode_reduce_kernel(
        partial_out,
        partial_lse,
        context_lens,
        output,
        stride_po_s,
        stride_po_h,
        stride_po_k,
        stride_lse_s,
        stride_lse_h,
        stride_os,
        stride_oh,
        num_splits,
        split_kv_len,
        HEAD_DIM: tl.constexpr,
    ):
        """Split-KV Decode 二阶段归约：合并各分段 float32 输出与 base-2 LSE。"""
        seq_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        context_len = tl.load(context_lens + seq_idx).to(tl.int32)
        dim_offsets = tl.arange(0, HEAD_DIM)

        max_lse = float("-inf")
        sum_exp = 0.0
        accumulator = tl.zeros((HEAD_DIM,), dtype=tl.float32)

        lse_base = partial_lse + seq_idx * stride_lse_s + head_idx * stride_lse_h
        po_base = partial_out + seq_idx * stride_po_s + head_idx * stride_po_h
        # Online LSE 归约：O = sum_i(exp2(lse_i - m) * O_i) / sum_i(exp2(lse_i - m))。
        for split_idx in range(num_splits):
            if split_idx * split_kv_len < context_len:
                split_lse = tl.load(lse_base + split_idx)
                split_out = tl.load(po_base + split_idx * stride_po_k + dim_offsets)
                new_max = tl.maximum(max_lse, split_lse)
                alpha = tl.exp2(max_lse - new_max)
                beta = tl.exp2(split_lse - new_max)
                sum_exp = sum_exp * alpha + beta
                accumulator = accumulator * alpha + split_out * beta
                max_lse = new_max

        normalized = accumulator / sum_exp
        tl.store(
            output + seq_idx * stride_os + head_idx * stride_oh + dim_offsets,
            normalized.to(output.dtype.element_ty),
        )


def _validate_inputs(
    query: torch.Tensor,
    key_pool: torch.Tensor,
    value_pool: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    max_query_len: int,
    num_decode_seqs: int,
    out: torch.Tensor | None = None,
) -> None:
    """Paged 算子 API 边界校验（纯 Python 元数据检查，零 Host-Device 同步）。"""
    _require_triton()
    if not query.is_cuda:
        raise RuntimeError("FlashAttention backend 只支持 CUDA Tensor")
    if query.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"FlashAttention 不支持 dtype={query.dtype}")
    if key_pool.dtype != query.dtype or value_pool.dtype != query.dtype:
        raise ValueError("Q 与 KV pool dtype 必须一致")
    if query.ndim != 3:
        raise ValueError("Paged query 必须是 [num_tokens, num_heads, head_dim]")
    if key_pool.ndim != 4 or key_pool.shape != value_pool.shape:
        raise ValueError(
            "key_pool / value_pool 必须是同形状的 [num_blocks, block_size, num_kv_heads, head_dim]"
        )
    num_tokens, num_heads, head_dim = query.shape
    num_kv_heads = key_pool.shape[2]
    if key_pool.shape[3] != head_dim:
        raise ValueError("Q 与 KV pool 的 head_dim 必须一致")
    if num_heads % num_kv_heads != 0:
        raise ValueError("Query 头数必须能被 KV 头数整除")
    if head_dim < 16 or head_dim & (head_dim - 1):
        raise ValueError(f"head_dim 必须是不小于 16 的 2 的幂，实际为 {head_dim}")
    if query.stride(-1) != 1 or key_pool.stride(-1) != 1 or value_pool.stride(-1) != 1:
        raise ValueError("Q 与 KV pool 末维必须连续")
    if key_pool.stride() != value_pool.stride():
        raise ValueError("key_pool 与 value_pool 的内存 stride 必须一致")
    num_seqs = context_lens.shape[0]
    if tuple(query_start_loc.shape) != (num_seqs + 1,):
        raise ValueError("query_start_loc 形状应为 [num_seqs + 1]")
    if block_tables.ndim != 2 or block_tables.shape[0] != num_seqs:
        raise ValueError("block_tables 形状应为 [num_seqs, max_blocks]")
    if block_tables.stride(-1) != 1:
        raise ValueError("block_tables 末维必须连续")
    if max_query_len < 1:
        raise ValueError("max_query_len 必须大于 0")
    if num_decode_seqs < 0 or num_decode_seqs > num_seqs:
        raise ValueError(
            f"num_decode_seqs 必须落在 [0, {num_seqs}] 内，实际为 {num_decode_seqs}"
        )
    if num_tokens < num_seqs or (num_decode_seqs == num_seqs and num_tokens != num_seqs):
        raise ValueError("query Token 总数与 num_decode_seqs / num_seqs 不匹配")
    if out is not None:
        expected_out_shape = (num_tokens, num_heads, head_dim)
        if tuple(out.shape) != expected_out_shape:
            raise ValueError(
                "out 应为 %s，实际为 %s" % (expected_out_shape, tuple(out.shape))
            )
        if out.device != query.device:
            raise ValueError(
                "out 设备（%s）必须与 query（%s）一致" % (out.device, query.device)
            )
        if out.dtype != query.dtype:
            raise ValueError(
                "out dtype（%s）必须与 query（%s）一致" % (out.dtype, query.dtype)
            )
        if not out.is_contiguous():
            raise ValueError("out 必须内存连续（contiguous）")


def _cdiv(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _compute_decode_split_kv_plan(
    *,
    num_decode_seqs: int,
    num_kv_heads: int,
    max_blocks: int,
    block_size: int,
    dtype: torch.dtype,
) -> tuple[int, int]:
    """纯 CPU 推导 Paged Decode GQA 的 (num_splits, split_kv_len) 分片方案。

    与 `_paged_flash_decode_gqa_kernel` 共享唯一切分逻辑（零 Triton 依赖、零同步）：
    - `num_decode_seqs == 0` 时返回 `(0, 0)`（本步未进入 Decode GQA 通路）；
    - 小并发（`num_decode_seqs * num_kv_heads < 64`）且长上下文容量
      （`max_blocks * block_size >= 256`）时沿 KV 维切分并行归约；
    - 其余情形保持单 pass 零归约开销（`num_splits = 1`）。
    """
    if num_decode_seqs <= 0:
        return 0, 0
    block_n = 32 if dtype == torch.float32 else 64
    max_context_capacity = max_blocks * block_size
    base_ctas = num_decode_seqs * num_kv_heads
    if base_ctas < 64 and max_context_capacity >= 256:
        target_splits = min(8, max_context_capacity // 256)
        split_kv_len = (
            _cdiv(_cdiv(max_context_capacity, target_splits), block_n) * block_n
        )
        num_splits = _cdiv(max_context_capacity, split_kv_len)
        return num_splits, split_kv_len
    return 1, max_context_capacity


def _select_varlen_block_sizes(
    max_query_len: int, dtype: torch.dtype
) -> tuple[int, int, int, int]:
    """按单请求最大 Query 长度与 dtype 选取 Varlen Kernel 的 (BLOCK_M, BLOCK_N, num_warps,
    num_stages)。

    max_query_len <= 16 时用 tl.dot 允许的最小 BLOCK_M=16；float32 Tile 字节数翻倍，缩小
    Tile 以控制共享内存。
    """
    if max_query_len <= 16:
        return (16, 64, 4, 2) if dtype != torch.float32 else (16, 32, 4, 2)
    if dtype == torch.float32:
        return 32, 32, 4, 2
    return 64, 64, 4, 2


def paged_flash_attention_forward(
    query: torch.Tensor,
    key_pool: torch.Tensor,
    value_pool: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    max_query_len: int,
    num_decode_seqs: int,
    softmax_scale: float | None = None,
    *,
    out: torch.Tensor | None = None,
    decode_split_kv_plan: tuple[int, int] | None = None,
) -> torch.Tensor:
    """直接基于 physical block pool 执行 Paged FlashAttention（按 num_decode_seqs 分流
    Decode 与 Varlen）。

    query:                [num_tokens, num_heads, head_dim], model_dtype, contiguous
    key_pool:             [num_blocks, block_size, num_kv_heads, head_dim], model_dtype,
                          contiguous
    value_pool:           [num_blocks, block_size, num_kv_heads, head_dim], model_dtype,
                          contiguous
    query_start_loc:      [num_seqs + 1], long, contiguous
    block_tables:         [num_seqs, max_blocks], long, contiguous
    context_lens:         [num_seqs], long, contiguous
    max_query_len:        单请求最大 Query 长度
    num_decode_seqs:      前导单 Token（Decode）序列数（0 <= num_decode_seqs <=
                          num_seqs）；前缀走 GQA 头折叠 + Split-KV Decode 通路，后缀走
                          Varlen FlashAttention 通路
    out:                  可选预分配输出缓冲 [num_tokens, num_heads, head_dim]，同
                          device / dtype、contiguous；提供时由 Kernel 原地直写并返回
                          out 本身
    decode_split_kv_plan: 可选预计算的 Decode Split-KV 方案 (num_splits, split_kv_len)；
                          由 FlashAttentionMetadataBuilder 单步算一次跨层共享传入，
                          外部直接调用时为 None 自动现场推导

    Returns:
        output: [num_tokens, num_heads, head_dim], model_dtype, contiguous
    """
    _validate_inputs(
        query,
        key_pool,
        value_pool,
        query_start_loc,
        block_tables,
        context_lens,
        max_query_len,
        num_decode_seqs,
        out=out,
    )
    assert triton is not None
    num_tokens, num_heads, head_dim = query.shape
    block_size = key_pool.shape[1]
    num_kv_heads = key_pool.shape[2]
    num_kv_groups = num_heads // num_kv_heads
    num_seqs, max_blocks = block_tables.shape
    num_prefill_seqs = num_seqs - num_decode_seqs
    # exp2 比 exp 更贴合 GPU SFU：把自然指数的 scale 换底到以 2 为底。
    scale_log2 = (head_dim**-0.5 if softmax_scale is None else softmax_scale) * math.log2(
        math.e
    )
    # float32 禁用 TF32，保证 float32 Parity 的 IEEE 精度；16 位输入走 Tensor Core 原生精
    # 度。
    input_precision = "ieee" if query.dtype == torch.float32 else "tf32"

    output = (
        out
        if out is not None
        else torch.empty(
            (num_tokens, num_heads, head_dim), dtype=query.dtype, device=query.device
        )
    )

    if num_decode_seqs > 0:
        # 零拷贝切出前导 Decode 子批，直接就地写 output[:num_decode_seqs]。
        decode_query = query[:num_decode_seqs]
        decode_output = output[:num_decode_seqs]
        decode_block_tables = block_tables[:num_decode_seqs]
        decode_context_lens = context_lens[:num_decode_seqs]

        block_m = max(16, triton.next_power_of_2(num_kv_groups))
        block_n = 32 if query.dtype == torch.float32 else 64
        if decode_split_kv_plan is not None:
            num_splits, split_kv_len = decode_split_kv_plan
        else:
            num_splits, split_kv_len = _compute_decode_split_kv_plan(
                num_decode_seqs=num_decode_seqs,
                num_kv_heads=num_kv_heads,
                max_blocks=max_blocks,
                block_size=block_size,
                dtype=query.dtype,
            )

        is_split_kv = num_splits > 1
        if is_split_kv:
            partial_out = torch.empty(
                (num_decode_seqs, num_heads, num_splits, head_dim),
                dtype=torch.float32,
                device=query.device,
            )
            partial_lse = torch.empty(
                (num_decode_seqs, num_heads, num_splits),
                dtype=torch.float32,
                device=query.device,
            )
            po_strides = (
                partial_out.stride(0),
                partial_out.stride(1),
                partial_out.stride(2),
            )
            lse_strides = (partial_lse.stride(0), partial_lse.stride(1))
        else:
            partial_out = decode_output
            partial_lse = decode_output
            po_strides = (0, 0, 0)
            lse_strides = (0, 0)

        _paged_flash_decode_gqa_kernel[(num_decode_seqs, num_kv_heads, num_splits)](
            decode_query,
            key_pool,
            value_pool,
            decode_block_tables,
            decode_context_lens,
            decode_output,
            partial_out,
            partial_lse,
            decode_query.stride(0),
            decode_query.stride(1),
            key_pool.stride(0),
            key_pool.stride(1),
            key_pool.stride(2),
            decode_block_tables.stride(0),
            decode_output.stride(0),
            decode_output.stride(1),
            *po_strides,
            *lse_strides,
            block_size,
            split_kv_len,
            scale_log2,
            NUM_KV_GROUPS=num_kv_groups,
            HEAD_DIM=head_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            IS_SPLIT_KV=is_split_kv,
            INPUT_PRECISION=input_precision,
            num_warps=4,
            num_stages=2,
        )
        if is_split_kv:
            _paged_flash_decode_reduce_kernel[(num_decode_seqs, num_heads)](
                partial_out,
                partial_lse,
                decode_context_lens,
                decode_output,
                *po_strides,
                *lse_strides,
                decode_output.stride(0),
                decode_output.stride(1),
                num_splits,
                split_kv_len,
                HEAD_DIM=head_dim,
                num_warps=2,
            )

    if num_prefill_seqs > 0:
        # query_start_loc[num_decode_seqs:] 已存相对整段 query / output 的全局偏移，直接零
        # 拷贝切片传入，
        # Kernel 自动读写 query[num_decode_seqs:] 与 output[num_decode_seqs:]。
        prefill_query_start_loc = query_start_loc[num_decode_seqs:]
        prefill_block_tables = block_tables[num_decode_seqs:]
        prefill_context_lens = context_lens[num_decode_seqs:]
        block_m, block_n, num_warps, num_stages = _select_varlen_block_sizes(
            max_query_len, query.dtype
        )
        grid = (triton.cdiv(max_query_len, block_m), num_heads, num_prefill_seqs)
        _paged_flash_varlen_kernel[grid](
            query,
            key_pool,
            value_pool,
            prefill_query_start_loc,
            prefill_block_tables,
            prefill_context_lens,
            output,
            query.stride(0),
            query.stride(1),
            key_pool.stride(0),
            key_pool.stride(1),
            key_pool.stride(2),
            prefill_block_tables.stride(0),
            output.stride(0),
            output.stride(1),
            block_size,
            scale_log2,
            NUM_KV_GROUPS=num_kv_groups,
            HEAD_DIM=head_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            INPUT_PRECISION=input_precision,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return output


@dataclass(frozen=True)
class FlashAttentionMetadata(AttentionMetadata):
    """FlashAttentionBackend 单次前向跨层共享的专属 metadata（直接持有扁平分页寻址元数
    据）。

    decode_num_splits:   本步前导 Decode 通路使用的 Split-KV 分片数（0 表示本步无 Decode
                         序列，1 表示单 pass，>= 2 表示触发二阶段 Split-KV 归约）。
    decode_split_kv_len: 单片 Split-KV 覆盖的 KV 长度（无 Decode 序列时为 0），与
                         decode_num_splits 成对供每层 Kernel 直接复用、零重复推导。
    """

    query_start_loc: torch.Tensor
    max_query_len: int
    num_decode_seqs: int
    block_tables: torch.Tensor
    context_lens: torch.Tensor
    decode_num_splits: int = 0
    decode_split_kv_len: int = 0


class FlashAttentionMetadataBuilder(AttentionMetadataBuilder[FlashAttentionMetadata]):
    """Kernel 直接消费扁平分页寻址张量与前导 Decode 序列数，并在纯 CPU 侧计算
    Split-KV 分片方案供本步全部 Transformer 层复用。"""

    def build(self, raw_attn_metadata: RawAttentionMetadata) -> FlashAttentionMetadata:
        decode_num_splits, decode_split_kv_len = _compute_decode_split_kv_plan(
            num_decode_seqs=raw_attn_metadata.num_decode_seqs,
            num_kv_heads=self.num_kv_heads,
            max_blocks=raw_attn_metadata.block_tables.shape[1],
            block_size=self.block_size,
            dtype=self.dtype,
        )
        return FlashAttentionMetadata(
            slot_mapping=raw_attn_metadata.slot_mapping,
            query_start_loc=raw_attn_metadata.query_start_loc,
            max_query_len=raw_attn_metadata.max_query_len,
            num_decode_seqs=raw_attn_metadata.num_decode_seqs,
            block_tables=raw_attn_metadata.block_tables,
            context_lens=raw_attn_metadata.context_lens,
            decode_num_splits=decode_num_splits,
            decode_split_kv_len=decode_split_kv_len,
        )


class FlashAttentionBackend(AttentionBackend[FlashAttentionMetadata]):
    """Triton FlashAttention backend：消费扁平变长 Query 并直接按 block_tables 寻址
    physical block pool。"""

    kind = "flash"

    def __init__(self) -> None:
        _require_triton()

    @classmethod
    def get_builder_cls(cls) -> type[FlashAttentionMetadataBuilder]:
        return FlashAttentionMetadataBuilder

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_pool: PagedKVPool,
        attn_metadata: FlashAttentionMetadata,
        scaling: float,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """按 slot_mapping 就地写池并执行 Triton Paged Varlen / Split-KV FlashAttention。

        query:       [num_tokens, num_heads, head_dim],    model_dtype, contiguous
        key / value: [num_tokens, num_kv_heads, head_dim], model_dtype, contiguous
        kv_pool:     (key_pool, value_pool)，各 [num_blocks, block_size, num_kv_heads,
                     head_dim]，
                     model_dtype, contiguous（本方法内就地写入本步新 K/V）
        out:         可选预分配输出缓冲 [num_tokens, num_heads * head_dim]，同 device /
                     dtype、contiguous；提供时零拷贝 view 为 3D 供 Kernel 原地直写并
                     返回 out。
        Returns:     [num_tokens, num_heads * head_dim],   model_dtype, contiguous
        """
        if out is not None:
            validate_attention_out(out, query)
        write_kv_to_paged_pool(key, value, kv_pool, attn_metadata.slot_mapping)
        num_tokens = query.shape[0]
        key_pool, value_pool = kv_pool
        output = paged_flash_attention_forward(
            query,
            key_pool,
            value_pool,
            attn_metadata.query_start_loc,
            attn_metadata.block_tables,
            attn_metadata.context_lens,
            attn_metadata.max_query_len,
            attn_metadata.num_decode_seqs,
            softmax_scale=scaling,
            # view_as: [num_tokens, num_heads * head_dim] -> [num_tokens, num_heads,
            # head_dim], contiguous（零拷贝）
            out=out.view_as(query) if out is not None else None,
            decode_split_kv_plan=(
                attn_metadata.decode_num_splits,
                attn_metadata.decode_split_kv_len,
            ),
        )
        if out is not None:
            return out
        # output 底层已是 contiguous 的 [num_tokens, num_heads, head_dim]，view 为
        # [num_tokens, num_heads * head_dim]，零拷贝。
        return output.view(num_tokens, -1)


__all__ = [
    "FlashAttentionBackend",
    "FlashAttentionMetadata",
    "FlashAttentionMetadataBuilder",
    "paged_flash_attention_forward",
]
