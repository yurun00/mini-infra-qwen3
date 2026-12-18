"""设备端贪心采样算子（Worker 层 Sampler）。

只吃裸 logits 张量、吐 token 张量，对请求状态、调度策略与计时完全无感知。
"""

import torch


def greedy_sample(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """对目标位置做贪心采样（取 argmax）。

    支持两种输入布局（零 Host-Device 同步）：
    - 3D `[batch, seq_len, vocab_size]`：取每行最后位置 `logits[:, -1, :]`；
    - 2D `[num_sampled, vocab_size]`：直接对已由 `logits_indices` 筛选出的目标行采样
      （`num_sampled == 0` 时返回空张量）。

    Returns:
        (next_token, last_logits)：`next_token` 为 `[N, 1]` int64，`last_logits` 为 `[N,
        vocab_size]`。
    """
    last_logits = logits[:, -1, :] if logits.ndim == 3 else logits
    if last_logits.shape[0] == 0:
        return (
            torch.empty((0, 1), dtype=torch.long, device=logits.device),
            last_logits,
        )
    next_token = torch.argmax(last_logits, dim=-1, keepdim=True)
    return next_token, last_logits


__all__ = [
    "greedy_sample",
]
