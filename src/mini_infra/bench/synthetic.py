"""基准测试合成序列生成辅助工具（基于 CPU PyTorch 随机生成器）。"""

from __future__ import annotations

import zlib
from collections.abc import Sequence

import torch

from mini_infra.bench.cases import SharedPrefix


def make_sequence(
    length: int,
    vocab_size: int,
    salt: int = 0,
) -> list[int]:
    """生成单条指定长度与词表大小的合成 prompt sequence。

    基于 CPU Generator 与固定 seed 生成确定性 randint 序列。

    Args:
        length: 序列长度。
        vocab_size: 词表大小。
        salt: 随机盐值偏移量，默认 0。

    Returns:
        包含 Python int 的序列列表，长度为 length。
    """
    generator = torch.Generator(device="cpu").manual_seed(1234 + length + salt)
    low = 1000 if vocab_size > 1000 else 1
    high = min(vocab_size, 100000)
    ids = torch.randint(low, high, (length,), generator=generator)
    return ids.tolist()


def _named_prefix_salt(prefix_id: str) -> int:
    """将具名前缀 ID 映射为确定性负盐值（与正向后缀盐 `23 * (index + 1)` 完全隔离）。"""
    return -(1000 + (zlib.crc32(prefix_id.encode("utf-8")) % 1_000_000))


def make_sequences(
    lengths: Sequence[int],
    vocab_size: int,
    *,
    shared_prefixes: Sequence[SharedPrefix | None] | None = None,
) -> list[list[int]]:
    """批量生成指定长度列表的合成 prompt sequences（支持等长、不等长与多组共享前缀）。

    - `shared_prefixes is None`：每条序列按固定 salt 规则 `23 * (index + 1)` 独立生成；
    - `shared_prefixes is not None`：按逐请求 `SharedPrefix(prefix_id, length)` 生成共享
      前缀（相同 `prefix_id` 复用同一确定性前缀流，不同 `prefix_id` 确定性隔离，`None`
      表示无共享前缀），后接逐请求私有后缀。

    Args:
        lengths: 各序列总长度列表（含共享前缀），如 [128, 128] 或 [16, 32, 64, 128]。
        vocab_size: 词表大小。
        shared_prefixes: 可选逐请求共享前缀序列，长度须等于 `lengths`。

    Returns:
        包含各序列 Python int 列表的列表。
    """
    if shared_prefixes is None:
        return [
            make_sequence(length, vocab_size, salt=23 * (index + 1))
            for index, length in enumerate(lengths)
        ]

    max_len_by_prefix_id: dict[str, int] = {}
    for prefix in shared_prefixes:
        if prefix is None:
            continue
        if prefix.length > max_len_by_prefix_id.get(prefix.prefix_id, 0):
            max_len_by_prefix_id[prefix.prefix_id] = prefix.length

    prefix_tokens_by_id = {
        prefix_id: make_sequence(max_len, vocab_size, salt=_named_prefix_salt(prefix_id))
        for prefix_id, max_len in max_len_by_prefix_id.items()
    }

    sequences: list[list[int]] = []
    for index, (length, prefix) in enumerate(zip(lengths, shared_prefixes)):
        prefix_tokens = (
            prefix_tokens_by_id[prefix.prefix_id][: prefix.length]
            if prefix is not None
            else []
        )
        prefix_len = prefix.length if prefix is not None else 0
        suffix = make_sequence(length - prefix_len, vocab_size, salt=23 * (index + 1))
        sequences.append(prefix_tokens + suffix)
    return sequences


__all__ = [
    "make_sequence",
    "make_sequences",
]
