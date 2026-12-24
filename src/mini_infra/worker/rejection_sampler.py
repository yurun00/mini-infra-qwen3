"""设备端贪心 Rejection Sampler（归属 ④ worker data plane）。

在贪心 Speculative Decoding（temperature = 0）下，Draft 提出的 k 个候选 Token
`[d_0, ..., d_{k-1}]` 与 Target 一次块验证产出的 k + 1 个贪心 Token
`[t_0, ..., t_k]` 逐位比对：
- 接受最长匹配前缀长度 `a = longest_matching_prefix(d, t)`（`0 <= a <= k`）；
- 追加位置 `a` 处的 Target Token `t_a`（`a < k` 时为 Correction Token，`a == k`
  时为 Bonus Token），总计产出 `a + 1` 个有效 Token；
- 拒绝位 `[a + 1, max_spec_len]` 填充 `PLACEHOLDER_TOKEN_ID = -1`。

全部设备端计算零 CPU-GPU 同步，供 `ModelRunner.execute_model` 在步尾单次同步前调用。
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch

# 被拒绝位置及变长验证右侧补齐位的占位 Token ID
PLACEHOLDER_TOKEN_ID = -1


class RejectionSampleOutput(NamedTuple):
    """设备端贪心验证输出张量。

    sampled_token_ids:   [num_seqs, max_spec_len + 1], int64, contiguous
                         每行前 num_accepted_tokens[i] + 1 位为有效产出 Token，其余为
                         PLACEHOLDER_TOKEN_ID
    num_accepted_tokens: [num_seqs], int64, contiguous
                         每条序列接受的 Draft 候选 Token 数（0 <= a <= k_i）
    """

    sampled_token_ids: torch.Tensor
    num_accepted_tokens: torch.Tensor


def longest_matching_prefix(
    draft_token_ids: Sequence[int], target_token_ids: Sequence[int]
) -> int:
    """计算 Draft 候选与 Target 贪心输出的最长公共前缀长度。"""
    limit = min(len(draft_token_ids), len(target_token_ids))
    matched = 0
    while matched < limit and draft_token_ids[matched] == target_token_ids[matched]:
        matched += 1
    return matched


def greedy_rejection_sample(
    draft_token_ids: torch.Tensor,
    target_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor | None = None,
) -> RejectionSampleOutput:
    """设备端向量化贪心 Rejection Sampling（零 CPU-GPU 同步）。

    张量契约：
    - draft_token_ids:  [B, K],     int64, 同设备（允许 K == 0）
    - target_token_ids: [B, K + 1], int64, 同设备
    - num_draft_tokens: [B],        int64, 同设备或 None（变长验证各行有效 k_b <= K）
    - 返回 sampled_token_ids [B, K + 1] (int64, contiguous) 与
      num_accepted_tokens [B] (int64, contiguous)
    """
    if draft_token_ids.ndim != 2 or target_token_ids.ndim != 2:
        raise ValueError("draft_token_ids 与 target_token_ids 必须为 2D 张量")
    num_seqs, max_spec_len = draft_token_ids.shape
    if target_token_ids.shape != (num_seqs, max_spec_len + 1):
        raise ValueError(
            f"target_token_ids 形状 {tuple(target_token_ids.shape)} "
            f"必须等于 ({num_seqs}, {max_spec_len + 1})"
        )
    device = target_token_ids.device
    if num_seqs == 0:
        return RejectionSampleOutput(
            sampled_token_ids=torch.empty(
                (0, max_spec_len + 1), dtype=torch.long, device=device
            ),
            num_accepted_tokens=torch.empty((0,), dtype=torch.long, device=device),
        )
    if max_spec_len == 0:
        return RejectionSampleOutput(
            sampled_token_ids=target_token_ids.contiguous(),
            num_accepted_tokens=torch.zeros((num_seqs,), dtype=torch.long, device=device),
        )

    matches = draft_token_ids == target_token_ids[:, :max_spec_len]
    if num_draft_tokens is not None:
        if num_draft_tokens.shape != (num_seqs,):
            raise ValueError(
                f"num_draft_tokens 形状 {tuple(num_draft_tokens.shape)} "
                f"必须等于 ({num_seqs},)"
            )
        draft_positions = torch.arange(
            max_spec_len, dtype=torch.long, device=device
        ).unsqueeze(0)
        matches = matches & (draft_positions < num_draft_tokens.unsqueeze(1))

    # cumprod 将首个不匹配位及之后全部清零，求和即最长匹配前缀长度 a
    accepted_mask = torch.cumprod(matches.to(torch.int64), dim=-1)
    num_accepted_tokens = accepted_mask.sum(dim=-1)

    out_positions = torch.arange(
        max_spec_len + 1, dtype=torch.long, device=device
    ).unsqueeze(0)
    keep_mask = out_positions <= num_accepted_tokens.unsqueeze(1)
    sampled_token_ids = torch.where(keep_mask, target_token_ids, PLACEHOLDER_TOKEN_ID)
    return RejectionSampleOutput(
        sampled_token_ids=sampled_token_ids.contiguous(),
        num_accepted_tokens=num_accepted_tokens.contiguous(),
    )


def verify_flat_target_tokens(
    flat_target_tokens: torch.Tensor,
    draft_tokens_by_sampled_seq: Sequence[Sequence[int]],
) -> RejectionSampleOutput:
    """将展平的变长 Target 采样 Token 按各序列候选数打包并执行设备端贪心验证。

    张量契约：
    - flat_target_tokens:          [total_sampled_tokens], int64, 目标设备
    - draft_tokens_by_sampled_seq: 长度为 num_sampled_seqs 的候选序列（普通 1-Token
                                   Decode / Prefill 尾块为空序列 ()）
    - Host 侧批量拼装后单次 H2D 上卡，随后全量在设备端完成 gather 与验证（零同步）。
    """
    if flat_target_tokens.ndim != 1:
        raise ValueError(
            f"flat_target_tokens 必须为 1D 张量，实际维度为 {flat_target_tokens.ndim}"
        )
    device = flat_target_tokens.device
    num_seqs = len(draft_tokens_by_sampled_seq)
    if num_seqs == 0:
        if flat_target_tokens.shape[0] != 0:
            raise ValueError(
                "draft_tokens_by_sampled_seq 为空时 flat_target_tokens 须为空"
            )
        return RejectionSampleOutput(
            sampled_token_ids=torch.empty((0, 1), dtype=torch.long, device=device),
            num_accepted_tokens=torch.empty((0,), dtype=torch.long, device=device),
        )

    max_spec_len = max(len(drafts) for drafts in draft_tokens_by_sampled_seq)
    total_expected = sum(len(drafts) + 1 for drafts in draft_tokens_by_sampled_seq)
    if flat_target_tokens.shape[0] != total_expected:
        raise ValueError(
            f"flat_target_tokens 长度 {flat_target_tokens.shape[0]} "
            f"与预期总采样数 {total_expected} 不一致"
        )
    if max_spec_len == 0:
        return RejectionSampleOutput(
            sampled_token_ids=flat_target_tokens.contiguous().view(num_seqs, 1),
            num_accepted_tokens=torch.zeros((num_seqs,), dtype=torch.long, device=device),
        )

    # Host 侧单张打包 [draft_rows (K) | gather_indices (K + 1) | num_drafts (1)]
    # 合并为单次异步 H2D，避免逐序列零碎上卡。
    cols = 2 * max_spec_len + 2
    rows: list[list[int]] = []
    offset = 0
    for drafts in draft_tokens_by_sampled_seq:
        num_drafts = len(drafts)
        num_target = num_drafts + 1
        row = [PLACEHOLDER_TOKEN_ID] * cols
        if num_drafts > 0:
            row[:num_drafts] = drafts
        # 有效 gather 位置为 [offset, offset + num_target)；右侧补齐复用末位合法索引，
        # 保证索引永不越界，后续由 keep_mask 覆写为 PLACEHOLDER_TOKEN_ID。
        gather_start = max_spec_len
        row[gather_start : gather_start + num_target] = range(offset, offset + num_target)
        if num_target < max_spec_len + 1:
            last_target_idx = offset + num_target - 1
            for col in range(gather_start + num_target, gather_start + max_spec_len + 1):
                row[col] = last_target_idx
        row[cols - 1] = num_drafts
        rows.append(row)
        offset += num_target

    packed_cpu = torch.tensor(rows, dtype=torch.long)
    if device.type == "cuda":
        packed_cpu = packed_cpu.pin_memory()
    packed_gpu = packed_cpu.to(device=device, non_blocking=device.type == "cuda")
    draft_gpu = packed_gpu[:, :max_spec_len]
    gather_indices_gpu = packed_gpu[:, max_spec_len : 2 * max_spec_len + 1]
    num_drafts_gpu = packed_gpu[:, cols - 1]
    target_2d = flat_target_tokens[gather_indices_gpu]
    return greedy_rejection_sample(draft_gpu, target_2d, num_drafts_gpu)


def extract_sampled_token_ids(
    result: RejectionSampleOutput,
) -> tuple[tuple[int, ...], ...]:
    """单次合并 D2H 将验证结果解包为逐序列新采样 Token 元组（不含上轮末位与
    PLACEHOLDER_TOKEN_ID）。

    仅应在步尾 synchronize 之后调用；每个序列元组长度恒为 num_accepted + 1（前
    num_accepted 个为接受草稿，末位为 Correction / Bonus Token）。
    """
    if result.sampled_token_ids.shape[0] == 0:
        return ()
    packed = torch.cat(
        (result.sampled_token_ids, result.num_accepted_tokens.unsqueeze(1)), dim=1
    ).tolist()
    return tuple(tuple(int(tok) for tok in row[: int(row[-1]) + 1]) for row in packed)


__all__ = [
    "PLACEHOLDER_TOKEN_ID",
    "RejectionSampleOutput",
    "extract_sampled_token_ids",
    "greedy_rejection_sample",
    "longest_matching_prefix",
    "verify_flat_target_tokens",
]
