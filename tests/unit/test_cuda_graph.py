"""Decode CUDA Graph 的 CPU 侧单元测试：cudagraph batch size 分桶、InputBatch padded decode 布局与入口守卫。

CUDA Graph 录制 / 重放本身需要 GPU，见 tests/gpu/parity/test_cuda_graph_parity.py。
"""

import pytest
import torch

from mini_infra.verification.smoke import build_tiny_model
from mini_infra.worker import (
    InputBatch,
    PagedRunner,
    SeqInput,
    compute_cudagraph_batch_sizes,
)
from mini_infra.worker.cuda_graph import weak_ref_tensor

CPU = torch.device("cpu")


def _make_batch(cudagraph_batch_sizes: tuple[int, ...] = (1, 2, 4)) -> InputBatch:
    return InputBatch(
        max_num_reqs=4,
        max_num_tokens=32,
        max_blocks_per_req=5,
        block_size=4,
        device=CPU,
        cudagraph_batch_sizes=cudagraph_batch_sizes,
    )


def _static_ptrs(step_in) -> tuple[int, ...]:
    meta = step_in.raw_attn_metadata
    return (
        step_in.input_ids.data_ptr(),
        step_in.position_ids.data_ptr(),
        meta.slot_mapping.data_ptr(),
        meta.query_start_loc.data_ptr(),
        meta.context_lens.data_ptr(),
        meta.block_tables.data_ptr(),
        step_in.logits_indices.data_ptr(),
    )


@pytest.mark.parametrize(
    ("max_num_reqs", "expected"),
    [
        (1, (1,)),
        (3, (1, 2, 3)),
        (6, (1, 2, 4, 6)),
        (8, (1, 2, 4, 8)),
        (20, (1, 2, 4, 8, 16, 20)),
        (32, (1, 2, 4, 8, 16, 24, 32)),
        (600, (1, 2, 4, *range(8, 513, 8))),
    ],
)
def test_compute_cudagraph_batch_sizes(max_num_reqs: int, expected: tuple[int, ...]):
    assert compute_cudagraph_batch_sizes(max_num_reqs) == expected


def test_compute_cudagraph_batch_sizes_rejects_non_positive():
    with pytest.raises(ValueError, match="max_num_reqs"):
        compute_cudagraph_batch_sizes(0)


def test_uniform_decode_is_padded_to_cudagraph_batch_size_with_dummy_layout():
    """3 条 Decode 补齐至 4：伪序列只写 null block slot 0，context_len=1，block table 满宽；
    与 prepare_dummy_decode(4) 同形、同 stride、同基址（录制 / 重放地址一致）。"""
    batch = _make_batch()
    batch.prepare_step(
        [
            SeqInput(0, [1, 2, 3, 4, 5], start_pos=0),
            SeqInput(1, [6, 7], start_pos=0),
            SeqInput(2, [8, 9, 10], start_pos=0),
        ],
        new_blocks_by_slot=[(0, [3, 7]), (1, [2]), (2, [5])],
    )

    decode = batch.prepare_step(
        [
            SeqInput(0, [11], start_pos=5),
            SeqInput(1, [12], start_pos=2),
            SeqInput(2, [13], start_pos=3),
        ]
    )
    meta = decode.raw_attn_metadata
    assert decode.is_cudagraph_batch
    assert decode.input_ids.tolist() == [11, 12, 13, 0]
    assert decode.position_ids.tolist() == [5, 2, 3, 0]
    # 真实序列 slot = block_id * 4 + pos % 4；伪序列写 null block 首个 slot（0）
    assert meta.slot_mapping.tolist() == [7 * 4 + 1, 2 * 4 + 2, 5 * 4 + 3, 0]
    assert meta.query_start_loc.tolist() == [0, 1, 2, 3, 4]
    assert meta.context_lens.tolist() == [6, 3, 4, 1]
    assert decode.logits_indices.tolist() == [0, 1, 2, 3]
    assert meta.max_query_len == 1
    assert meta.num_decode_seqs == 4
    # 满宽 block table：列数恒为 max_blocks_per_req，与本步真实最大块数（2）无关
    assert tuple(meta.block_tables.shape) == (4, 5)
    assert meta.block_tables[:3].tolist() == [
        [3, 7, 0, 0, 0],
        [2, 0, 0, 0, 0],
        [5, 0, 0, 0, 0],
    ]

    dummy = batch.prepare_dummy_decode(4)
    assert dummy.is_cudagraph_batch
    assert _static_ptrs(dummy) == _static_ptrs(decode)
    assert dummy.raw_attn_metadata.block_tables.shape == meta.block_tables.shape
    assert dummy.raw_attn_metadata.block_tables.stride() == meta.block_tables.stride()
    assert dummy.input_ids.tolist() == [0, 0, 0, 0]
    assert dummy.raw_attn_metadata.slot_mapping.tolist() == [0, 0, 0, 0]
    assert dummy.raw_attn_metadata.context_lens.tolist() == [1, 1, 1, 1]
    assert dummy.raw_attn_metadata.query_start_loc.tolist() == [0, 1, 2, 3, 4]
    assert dummy.logits_indices.tolist() == [0, 1, 2, 3]

    # 恰为 cudagraph batch size 时无需伪序列，仍走 cudagraph 布局
    exact = batch.prepare_step(
        [SeqInput(0, [14], start_pos=6), SeqInput(2, [15], start_pos=4)],
        retired_batch_slots=[1],
        new_blocks_by_slot=[(2, [6])],
    )
    assert exact.is_cudagraph_batch
    assert exact.input_ids.tolist() == [14, 15]
    assert exact.raw_attn_metadata.block_tables.tolist() == [
        [3, 7, 0, 0, 0],
        [5, 6, 0, 0, 0],
    ]


def test_non_uniform_decode_steps_keep_compact_eager_layout():
    """混批 / 不采样的单 Token chunk / 超出最大 cudagraph batch size / 未启用分桶时均不补齐。"""
    batch = _make_batch(cudagraph_batch_sizes=(1, 2))
    batch.prepare_step(
        [SeqInput(0, [1, 2], start_pos=0), SeqInput(1, [3], start_pos=0)],
        new_blocks_by_slot=[(0, [1]), (1, [2]), (2, [3])],
    )

    mixed = batch.prepare_step(
        [SeqInput(0, [4], start_pos=2), SeqInput(1, [5, 6], start_pos=1)]
    )
    assert not mixed.is_cudagraph_batch
    assert tuple(mixed.raw_attn_metadata.block_tables.shape) == (2, 1)

    unsampled = batch.prepare_step(
        [
            SeqInput(0, [7], start_pos=3),
            SeqInput(1, [8], start_pos=3, should_sample=False),
        ]
    )
    assert not unsampled.is_cudagraph_batch
    assert unsampled.logits_indices.tolist() == [0]

    oversize = batch.prepare_step(
        [
            SeqInput(0, [9], start_pos=3),
            SeqInput(1, [10], start_pos=3),
            SeqInput(2, [11], start_pos=0),
        ]
    )
    assert not oversize.is_cudagraph_batch
    assert oversize.input_ids.tolist() == [9, 10, 11]

    disabled = _make_batch(cudagraph_batch_sizes=())
    disabled.prepare_step([SeqInput(0, [1], start_pos=0)], new_blocks_by_slot=[(0, [1])])
    step = disabled.prepare_step([SeqInput(0, [2], start_pos=1)])
    assert not step.is_cudagraph_batch
    assert tuple(step.raw_attn_metadata.block_tables.shape) == (1, 1)


@pytest.mark.parametrize("sizes", [(2, 1), (1, 1, 2), (0, 2), (1, 5)])
def test_input_batch_rejects_invalid_cudagraph_batch_sizes(sizes: tuple[int, ...]):
    with pytest.raises(ValueError, match="cudagraph_batch_sizes"):
        _make_batch(cudagraph_batch_sizes=sizes)


def test_prepare_dummy_decode_requires_cudagraph_batch_size():
    with pytest.raises(ValueError, match="cudagraph_batch_sizes"):
        _make_batch().prepare_dummy_decode(3)


def test_paged_runner_cudagraph_guards():
    model = build_tiny_model()
    with pytest.raises(ValueError, match="CUDA"):
        PagedRunner(model, 4, is_cudagraph_enabled=True)
    runner = PagedRunner(model, 4)
    runner.initialize_input_batch(max_blocks_per_req=2, max_num_reqs=2)
    assert runner.input_batch.cudagraph_batch_sizes == ()
    with pytest.raises(RuntimeError, match="cuda graph"):
        runner.capture_model()


def test_weak_ref_tensor_rejects_cpu_tensor():
    with pytest.raises(ValueError, match="CUDA"):
        weak_ref_tensor(torch.zeros((2, 4)))
