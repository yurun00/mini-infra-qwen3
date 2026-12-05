"""历史对照：稠密矩形批次左 Padding 组装辅助函数（归属 ④ worker/legacy）。"""

from collections.abc import Sequence

import torch


def left_pad_sequences(
    token_sequences: Sequence[Sequence[int] | torch.Tensor],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """把一组非空的一维 Token 序列左 Padding 为矩形 Tensor。

    Returns:
        input_ids:      [B, L], long, contiguous
        attention_mask: [B, L], bool, contiguous
        position_ids:   [B, L], long, contiguous
        prompt_lengths: [B],    long, contiguous
    """
    if not token_sequences:
        raise ValueError("token_sequences 不能为空")
    prompt_lengths = []
    normalized = []
    for sequence in token_sequences:
        tensor = torch.as_tensor(sequence, dtype=torch.long, device=device)
        if tensor.ndim != 1 or tensor.numel() < 1:
            raise ValueError("每个 Prompt 必须是一维非空 Token 序列")
        normalized.append(tensor)
        prompt_lengths.append(tensor.numel())

    padded_prompt_length = max(prompt_lengths)
    batch_size = len(normalized)
    input_ids = torch.full(
        (batch_size, padded_prompt_length),
        pad_token_id,
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.zeros(
        (batch_size, padded_prompt_length), dtype=torch.bool, device=device
    )
    for row_idx, sequence in enumerate(normalized):
        prompt_length = sequence.numel()
        input_ids[row_idx, padded_prompt_length - prompt_length :] = sequence
        attention_mask[row_idx, padded_prompt_length - prompt_length :] = True

    # 真实 Token 的逻辑位置从 0 开始；Padding 位置记为 0（会被 attention_mask 屏蔽）。
    position_ids = attention_mask.long().cumsum(dim=-1) - 1
    position_ids.clamp_(min=0)
    return (
        input_ids,
        attention_mask,
        position_ids,
        torch.tensor(prompt_lengths, dtype=torch.long, device=device),
    )


__all__ = [
    "left_pad_sequences",
]
