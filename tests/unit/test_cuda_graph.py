"""Decode CUDA Graph 的 CPU 侧单元测试：cudagraph batch size 分桶、InputBatch padded
decode 布局与入口守卫。

CUDA Graph 录制 / 重放本身需要 GPU，见 tests/gpu/parity/test_cuda_graph_parity.py。
"""

import pytest
import torch

from mini_infra.bench.cases import CaseKey, WorkloadProfile
from mini_infra.bench.result.schema import (
    CudaGraphCaptureRecord,
    PiecewiseCaptureRecord,
    SchedulerCaseRecord,
)
from mini_infra.bench.scheduler.results import SchedulerCaseResult
from mini_infra.cli.commands.run import print_result
from mini_infra.config import (
    BatchingMethod,
    CudaGraphMode,
    EngineConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
)
from mini_infra.core import (
    Request,
    RequestState,
    RequestStatus,
    SchedulePhase,
    make_requests,
)
from mini_infra.engine import (
    CudaGraphCaptureProfile,
    EngineCore,
    EngineLayout,
    PiecewiseCaptureProfile,
    ScheduleEvent,
    compute_host_submit_reduction,
    estimate_capture_break_even_decode_steps,
    summarize_schedule,
)
from mini_infra.engine.metrics import summarize_repeated_cudagraph_capture_profiles
from mini_infra.profiling import MemorySnapshotTracker
from mini_infra.verification.parity._pairwise_paged_runner import PairwisePagedRunner
from mini_infra.verification.parity.compare_cuda_graph import (
    RunnerParityCase,
    SchedulerParityCase,
    _select_padded_decode_batch_sizes,
    run_compare_cuda_graph,
)
from mini_infra.worker import (
    BlockTableUpdate,
    CudaGraphDispatcher,
    FullCaptureInputs,
    InputBatch,
    ModelRunner,
    PiecewiseCaptureInputs,
    SeqInput,
    compute_cudagraph_batch_sizes,
)
from mini_infra.worker.cuda_graph import (
    _PiecewiseWorkspace,
    _run_piecewise_final_segment,
    _run_piecewise_middle_segment,
    _run_piecewise_segment_0,
    weak_ref_tensor,
)

CPU = torch.device("cpu")


def _make_batch() -> InputBatch:
    return InputBatch(
        max_num_reqs=4,
        max_num_tokens=32,
        max_blocks_per_req=5,
        block_size=4,
        device=CPU,
    )


def _prepare_dispatched(
    batch: InputBatch,
    dispatcher: CudaGraphDispatcher,
    seq_inputs: list[SeqInput],
    **kwargs,
):
    step_mode, padded = dispatcher.dispatch_seq_inputs(seq_inputs)
    return batch.prepare_step(
        seq_inputs,
        cudagraph_mode=step_mode,
        padded_num_tokens=padded,
        **kwargs,
    )


def _backbone_static_ptrs(step_in) -> tuple[int, ...]:
    """返回骨干 CUDA Graph 绑定的 6 个静态输入张量基址（不含图外消费的
    logits_indices）。"""
    meta = step_in.raw_attn_metadata
    return (
        step_in.input_ids.data_ptr(),
        step_in.position_ids.data_ptr(),
        meta.slot_mapping.data_ptr(),
        meta.query_start_loc.data_ptr(),
        meta.context_lens.data_ptr(),
        meta.block_tables.data_ptr(),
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
    """3 条 Decode 补齐至 4：伪序列只写 null block slot 0，context_len=1，block table 满
    宽；
    与 prepare_dummy_full_decode(4) 同形、同 stride、同基址（录制 / 重放地址一致）。"""
    batch = _make_batch()
    dispatcher = CudaGraphDispatcher(batch_sizes=(1, 2, 4), max_num_reqs=4)
    _prepare_dispatched(
        batch,
        dispatcher,
        [
            SeqInput(0, [1, 2, 3, 4, 5], start_pos=0),
            SeqInput(1, [6, 7], start_pos=0),
            SeqInput(2, [8, 9, 10], start_pos=0),
        ],
        block_table_update=BlockTableUpdate(
            new_blocks_by_batch_slot=[(0, [3, 7]), (1, [2]), (2, [5])]
        ),
    )

    decode = _prepare_dispatched(
        batch,
        dispatcher,
        [
            SeqInput(0, [11], start_pos=5),
            SeqInput(1, [12], start_pos=2),
            SeqInput(2, [13], start_pos=3),
        ],
    )
    meta = decode.raw_attn_metadata
    assert decode.cudagraph_mode is CudaGraphMode.FULL_DECODE
    assert decode.num_actual_tokens == 3
    assert decode.input_ids.tolist() == [11, 12, 13, 0]
    assert decode.position_ids.tolist() == [5, 2, 3, 0]
    # 真实序列 slot = block_id * 4 + pos % 4；伪序列写 null block 首个 slot（0）
    assert meta.slot_mapping.tolist() == [7 * 4 + 1, 2 * 4 + 2, 5 * 4 + 3, 0]
    assert meta.query_start_loc.tolist() == [0, 1, 2, 3, 4]
    assert meta.context_lens.tolist() == [6, 3, 4, 1]
    assert decode.logits_indices.tolist() == [0, 1, 2]
    assert meta.max_query_len == 1
    assert meta.num_decode_seqs == 4
    # 满宽 block table：列数恒为 max_blocks_per_req，与本步真实最大块数（2）无关
    assert tuple(meta.block_tables.shape) == (4, 5)
    assert meta.block_tables[:3].tolist() == [
        [3, 7, 0, 0, 0],
        [2, 0, 0, 0, 0],
        [5, 0, 0, 0, 0],
    ]

    dummy = batch.prepare_dummy_full_decode(4)
    assert isinstance(dummy, FullCaptureInputs)
    assert _backbone_static_ptrs(dummy) == _backbone_static_ptrs(decode)
    assert decode.logits_indices.data_ptr() == batch.logits_indices_gpu.data_ptr()
    assert dummy.raw_attn_metadata.block_tables.shape == meta.block_tables.shape
    assert dummy.raw_attn_metadata.block_tables.stride() == meta.block_tables.stride()
    assert dummy.input_ids.tolist() == [0, 0, 0, 0]
    assert dummy.raw_attn_metadata.slot_mapping.tolist() == [0, 0, 0, 0]
    assert dummy.raw_attn_metadata.context_lens.tolist() == [1, 1, 1, 1]
    assert dummy.raw_attn_metadata.query_start_loc.tolist() == [0, 1, 2, 3, 4]

    # 恰为 cudagraph batch size 时无需伪序列，仍走 cudagraph 布局
    exact = _prepare_dispatched(
        batch,
        dispatcher,
        [SeqInput(0, [14], start_pos=6), SeqInput(2, [15], start_pos=4)],
        block_table_update=BlockTableUpdate(
            retired_batch_slots=[1],
            new_blocks_by_batch_slot=[(2, [6])],
        ),
    )
    assert exact.cudagraph_mode is CudaGraphMode.FULL_DECODE
    assert exact.num_actual_tokens == 2
    assert exact.input_ids.tolist() == [14, 15]
    assert exact.raw_attn_metadata.block_tables.tolist() == [
        [3, 7, 0, 0, 0],
        [5, 6, 0, 0, 0],
    ]


def test_non_uniform_decode_steps_keep_compact_eager_layout():
    """混批 / 超出最大 cudagraph batch size / 未启用分桶时回落 eager；单 Token 部分采样仍
    可走骨干图。"""
    batch = _make_batch()
    dispatcher = CudaGraphDispatcher(batch_sizes=(1, 2), max_num_reqs=4)
    _prepare_dispatched(
        batch,
        dispatcher,
        [SeqInput(0, [1, 2], start_pos=0), SeqInput(1, [3], start_pos=0)],
        block_table_update=BlockTableUpdate(
            new_blocks_by_batch_slot=[(0, [1]), (1, [2]), (2, [3])]
        ),
    )

    mixed = _prepare_dispatched(
        batch,
        dispatcher,
        [SeqInput(0, [4], start_pos=2), SeqInput(1, [5, 6], start_pos=1)],
    )
    assert mixed.cudagraph_mode is CudaGraphMode.NONE
    assert mixed.num_actual_tokens == 3
    assert tuple(mixed.raw_attn_metadata.block_tables.shape) == (2, 1)

    # lm_head 在图外按 logits_indices 执行，故含不采样项的纯单 Token 步仍走骨干 cudagraph
    unsampled = _prepare_dispatched(
        batch,
        dispatcher,
        [
            SeqInput(0, [7], start_pos=3),
            SeqInput(1, [8], start_pos=3, num_sampled_tokens=0),
        ],
    )
    assert unsampled.cudagraph_mode is CudaGraphMode.FULL_DECODE
    assert unsampled.num_actual_tokens == 2
    assert unsampled.logits_indices.tolist() == [0]
    assert tuple(unsampled.raw_attn_metadata.block_tables.shape) == (2, 5)

    oversize = _prepare_dispatched(
        batch,
        dispatcher,
        [
            SeqInput(0, [9], start_pos=3),
            SeqInput(1, [10], start_pos=3),
            SeqInput(2, [11], start_pos=0),
        ],
    )
    assert oversize.cudagraph_mode is CudaGraphMode.NONE
    assert oversize.num_actual_tokens == 3
    assert oversize.input_ids.tolist() == [9, 10, 11]

    disabled = _make_batch()
    disabled_dispatcher = CudaGraphDispatcher()
    _prepare_dispatched(
        disabled,
        disabled_dispatcher,
        [SeqInput(0, [1], start_pos=0)],
        block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(0, [1])]),
    )
    step = _prepare_dispatched(
        disabled, disabled_dispatcher, [SeqInput(0, [2], start_pos=1)]
    )
    assert step.cudagraph_mode is CudaGraphMode.NONE
    assert tuple(step.raw_attn_metadata.block_tables.shape) == (1, 1)


@pytest.mark.parametrize("sizes", [(2, 1), (1, 1, 2), (0, 2), (1, 5)])
def test_dispatcher_rejects_invalid_cudagraph_batch_sizes(sizes: tuple[int, ...]):
    with pytest.raises(ValueError, match="cudagraph_batch_sizes"):
        CudaGraphDispatcher(batch_sizes=sizes, max_num_reqs=4)


def test_prepare_dummy_full_decode_guards_capacity():
    with pytest.raises(ValueError, match="num_seqs"):
        _make_batch().prepare_dummy_full_decode(5)
    with pytest.raises(ValueError, match="num_seqs"):
        _make_batch().prepare_dummy_full_decode(0)


def test_paged_runner_cudagraph_guards(tiny_model_config):
    for mode in ("full-decode", "piecewise", "full-and-piecewise"):
        with pytest.raises(ValueError, match="CUDA"):
            ModelRunner(tiny_model_config, "cpu", 4, cudagraph_mode=mode)
    runner = ModelRunner(tiny_model_config, "cpu", 4)
    with pytest.raises(RuntimeError, match="initialize_input_batch"):
        runner.execute_model([SeqInput(0, (1,), start_pos=0)])
    runner.initialize_input_batch(max_blocks_per_req=2, max_num_reqs=2, max_num_tokens=8)
    runner.initialize_kv_cache(num_blocks=4)
    with pytest.raises(RuntimeError, match="cuda graph"):
        runner.capture_model()
    step_out = runner.execute_model(
        [SeqInput(0, (1, 2), start_pos=0)],
        block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(0, [1])]),
    )
    assert len(step_out.next_tokens) == 1


def test_weak_ref_tensor_rejects_cpu_tensor():
    with pytest.raises(ValueError, match="CUDA"):
        weak_ref_tensor(torch.zeros((2, 4)))


def test_input_batch_static_buffer_bytes_counts_backing_buffers_without_views():
    """static_buffer_bytes 只计入底层 3 个独立静态缓冲（meta_arena / slot_block_tables /
    block_tables），
    不重复统计共享切片视图。"""
    max_num_reqs, max_num_tokens, max_blocks_per_req = 4, 32, 5
    batch = _make_batch()
    arena_elems = 3 * max_num_reqs + 1 + 4 * max_num_tokens
    block_table_elems = max_num_reqs * max_blocks_per_req
    expected_bytes = (arena_elems + 2 * block_table_elems) * torch.long.itemsize
    assert batch.static_buffer_bytes == expected_bytes


def test_cudagraph_capture_profile_aggregation_and_break_even_helpers():
    assert summarize_repeated_cudagraph_capture_profiles([]) is None

    p1 = CudaGraphCaptureProfile(
        captured_batch_sizes=(1, 2, 4),
        capture_ms=100.0,
        capture_allocated_bytes=1024,
        capture_reserved_bytes=4 * 1024**2,
        static_buffer_bytes=8192,
    )
    p2 = CudaGraphCaptureProfile(
        captured_batch_sizes=(1, 2, 4),
        capture_ms=140.0,
        capture_allocated_bytes=2048,
        capture_reserved_bytes=2 * 1024**2,
        static_buffer_bytes=8192,
    )
    agg = summarize_repeated_cudagraph_capture_profiles([p1, p2])
    assert agg == CudaGraphCaptureProfile(
        captured_batch_sizes=(1, 2, 4),
        capture_ms=120.0,
        capture_allocated_bytes=2048,
        capture_reserved_bytes=4 * 1024**2,
        static_buffer_bytes=8192,
    )
    assert agg.to_dict() == {
        "cudagraph_mode": "full-decode",
        "captured_batch_sizes": [1, 2, 4],
        "capture_ms": 120.0,
        "capture_allocated_bytes": 2048,
        "capture_reserved_bytes": 4 * 1024**2,
        "static_buffer_bytes": 8192,
    }

    pw_spec = PiecewiseCaptureProfile(
        captured_token_sizes=(1, 2, 4, 8),
        num_segments=3,
        workspace_bytes=4096,
    )
    pw1 = CudaGraphCaptureProfile(
        cudagraph_mode="full-and-piecewise",
        captured_batch_sizes=(1, 2, 4),
        capture_ms=200.0,
        capture_allocated_bytes=2048,
        capture_reserved_bytes=8192,
        static_buffer_bytes=8192,
        piecewise=pw_spec,
    )
    pw2 = CudaGraphCaptureProfile(
        cudagraph_mode="full-and-piecewise",
        captured_batch_sizes=(1, 2, 4),
        capture_ms=240.0,
        capture_allocated_bytes=4096,
        capture_reserved_bytes=4096,
        static_buffer_bytes=8192,
        piecewise=pw_spec,
    )
    pw_agg = summarize_repeated_cudagraph_capture_profiles([pw1, pw2])
    assert pw_agg is not None
    assert pw_agg.to_dict() == {
        "cudagraph_mode": "full-and-piecewise",
        "captured_batch_sizes": [1, 2, 4],
        "capture_ms": 220.0,
        "capture_allocated_bytes": 4096,
        "capture_reserved_bytes": 8192,
        "static_buffer_bytes": 8192,
        "piecewise": {
            "captured_token_sizes": [1, 2, 4, 8],
            "num_segments": 3,
            "workspace_bytes": 4096,
        },
    }

    mismatch = CudaGraphCaptureProfile(
        captured_batch_sizes=(1, 2),
        capture_ms=90.0,
        static_buffer_bytes=8192,
    )
    with pytest.raises(AssertionError, match="identical static configuration"):
        summarize_repeated_cudagraph_capture_profiles([p1, mismatch])

    pw_mismatch = CudaGraphCaptureProfile(
        cudagraph_mode="full-and-piecewise",
        captured_batch_sizes=(1, 2, 4),
        capture_ms=200.0,
        static_buffer_bytes=8192,
        piecewise=PiecewiseCaptureProfile(
            captured_token_sizes=(1, 2, 4),
            num_segments=3,
            workspace_bytes=4096,
        ),
    )
    with pytest.raises(AssertionError, match="identical static configuration"):
        summarize_repeated_cudagraph_capture_profiles([pw1, pw_mismatch])

    assert estimate_capture_break_even_decode_steps(100.0, 40.0, 10.0) == pytest.approx(
        100.0 / 30.0
    )
    assert estimate_capture_break_even_decode_steps(100.0, 10.0, 10.0) is None
    assert estimate_capture_break_even_decode_steps(100.0, 10.0, 15.0) is None
    assert compute_host_submit_reduction(40.0, 0.4) == pytest.approx(0.99)
    assert compute_host_submit_reduction(10.0, 15.0) == pytest.approx(-0.5)
    assert compute_host_submit_reduction(0.0, 1.0) is None
    assert compute_host_submit_reduction(-1.0, 1.0) is None

    events = [
        ScheduleEvent(
            phase=SchedulePhase.PREFILL,
            admitted_request_ids=(0,),
            finished_request_ids=(),
            physical_batch_size=1,
            num_scheduled_requests=1,
            num_active_requests=1,
            num_generated_tokens=1,
            num_scheduled_tokens=8,
            step_ms=50.0,
            model_ms=48.0,
            cache_management_ms=2.0,
            scheduler_ms=0.1,
            live_kv_cache_bytes=0,
            host_submit_ms=12.0,
        ),
        ScheduleEvent(
            phase=SchedulePhase.DECODE,
            admitted_request_ids=(),
            finished_request_ids=(),
            physical_batch_size=1,
            num_scheduled_requests=1,
            num_active_requests=1,
            num_generated_tokens=1,
            num_scheduled_tokens=1,
            step_ms=10.0,
            model_ms=9.0,
            cache_management_ms=1.0,
            scheduler_ms=0.1,
            live_kv_cache_bytes=0,
            host_submit_ms=0.4,
            cudagraph_mode=CudaGraphMode.FULL_DECODE,
            cudagraph_actual_tokens=1,
            cudagraph_bucket_tokens=2,
            decode_num_splits=4,
        ),
        ScheduleEvent(
            phase=SchedulePhase.DECODE,
            admitted_request_ids=(),
            finished_request_ids=(0,),
            physical_batch_size=1,
            num_scheduled_requests=1,
            num_active_requests=1,
            num_generated_tokens=1,
            num_scheduled_tokens=1,
            step_ms=14.0,
            model_ms=13.0,
            cache_management_ms=1.0,
            scheduler_ms=0.1,
            live_kv_cache_bytes=0,
            host_submit_ms=0.6,
            cudagraph_mode=CudaGraphMode.FULL_DECODE,
            cudagraph_actual_tokens=1,
            cudagraph_bucket_tokens=2,
            decode_num_splits=1,
        ),
    ]
    state = RequestState(
        request=Request(request_idx=0, token_ids=tuple(range(8)), max_new_tokens=3),
        status=RequestStatus.FINISHED,
        admitted_ms=0.0,
        first_token_ms=50.0,
        completion_ms=74.0,
        token_times_ms=[50.0, 60.0, 74.0],
        finish_reason="max_tokens",
    )
    state.all_token_ids.extend([10, 11, 12])
    summary_with_decode = summarize_schedule(
        BatchingMethod.CONTINUOUS, [state], events, 1, 0.0, 0.0
    )
    assert summary_with_decode.schedule_metrics.num_decode_steps == 2
    assert summary_with_decode.schedule_metrics.mean_decode_step_ms == pytest.approx(12.0)
    assert summary_with_decode.schedule_metrics.mean_mixed_step_ms == 0.0
    assert summary_with_decode.schedule_metrics.host_submit_ms == pytest.approx(13.0)
    assert (
        summary_with_decode.schedule_metrics.mean_decode_host_submit_ms
        == pytest.approx(0.5)
    )
    assert summary_with_decode.schedule_metrics.mean_mixed_host_submit_ms == 0.0
    assert summary_with_decode.schedule_metrics.num_full_cudagraph_steps == 2
    assert summary_with_decode.schedule_metrics.num_piecewise_cudagraph_steps == 0
    assert summary_with_decode.schedule_metrics.num_eager_steps == 1
    assert summary_with_decode.schedule_metrics.cudagraph_padding_efficiency == (
        pytest.approx(0.5)
    )
    assert summary_with_decode.schedule_metrics.mean_prefill_step_tokens == (
        pytest.approx(8.0)
    )
    assert summary_with_decode.schedule_metrics.num_split_kv_decode_steps == 1
    assert summary_with_decode.schedule_metrics.mean_decode_num_splits == pytest.approx(
        2.5
    )

    # 纯 Eager 且未触发 Flash Decode 时，可选指标应为 None
    eager_only = summarize_schedule(
        BatchingMethod.CONTINUOUS, [state], [events[0]], 1, 0.0, 0.0
    )
    assert eager_only.schedule_metrics.cudagraph_padding_efficiency is None
    assert eager_only.schedule_metrics.mean_decode_num_splits is None
    assert eager_only.schedule_metrics.num_split_kv_decode_steps == 0

    with pytest.raises(ValueError, match="cudagraph_actual_tokens"):
        ScheduleEvent(
            phase=SchedulePhase.DECODE,
            admitted_request_ids=(),
            finished_request_ids=(),
            physical_batch_size=1,
            num_scheduled_requests=1,
            num_active_requests=1,
            num_generated_tokens=1,
            num_scheduled_tokens=1,
            step_ms=1.0,
            model_ms=1.0,
            cache_management_ms=0.0,
            scheduler_ms=0.0,
            live_kv_cache_bytes=0,
            cudagraph_mode=CudaGraphMode.FULL_DECODE,
            cudagraph_actual_tokens=4,
            cudagraph_bucket_tokens=2,
        )

    mixed_events = [
        events[0],
        ScheduleEvent(
            phase=SchedulePhase.MIXED,
            admitted_request_ids=(),
            finished_request_ids=(),
            physical_batch_size=2,
            num_scheduled_requests=2,
            num_active_requests=2,
            num_generated_tokens=1,
            num_scheduled_tokens=17,
            step_ms=20.0,
            model_ms=18.5,
            cache_management_ms=1.5,
            scheduler_ms=0.1,
            live_kv_cache_bytes=0,
            host_submit_ms=2.0,
            cudagraph_mode=CudaGraphMode.PIECEWISE,
            cudagraph_actual_tokens=17,
            cudagraph_bucket_tokens=24,
            decode_num_splits=2,
        ),
        ScheduleEvent(
            phase=SchedulePhase.MIXED,
            admitted_request_ids=(),
            finished_request_ids=(),
            physical_batch_size=2,
            num_scheduled_requests=2,
            num_active_requests=2,
            num_generated_tokens=1,
            num_scheduled_tokens=9,
            step_ms=16.0,
            model_ms=14.5,
            cache_management_ms=1.5,
            scheduler_ms=0.1,
            live_kv_cache_bytes=0,
            host_submit_ms=1.0,
            cudagraph_mode=CudaGraphMode.PIECEWISE,
            cudagraph_actual_tokens=9,
            cudagraph_bucket_tokens=16,
            decode_num_splits=2,
        ),
        events[2],
    ]
    summary_with_mixed = summarize_schedule(
        BatchingMethod.CONTINUOUS,
        [state],
        mixed_events,
        1,
        0.0,
        0.0,
        cudagraph_capture_profile=pw_agg,
    )
    assert summary_with_mixed.schedule_metrics.num_mixed_steps == 2
    assert summary_with_mixed.schedule_metrics.mean_mixed_step_ms == pytest.approx(18.0)
    assert summary_with_mixed.schedule_metrics.mean_mixed_host_submit_ms == pytest.approx(
        1.5
    )
    assert summary_with_mixed.schedule_metrics.num_full_cudagraph_steps == 1
    assert summary_with_mixed.schedule_metrics.num_piecewise_cudagraph_steps == 2
    # (17 + 9 + 1) / (24 + 16 + 2) = 27 / 42
    assert summary_with_mixed.schedule_metrics.cudagraph_padding_efficiency == (
        pytest.approx(27.0 / 42.0)
    )
    # PREFILL(8) + MIXED(17) + MIXED(9) -> mean = 34 / 3
    assert summary_with_mixed.schedule_metrics.mean_prefill_step_tokens == pytest.approx(
        34.0 / 3.0
    )
    assert summary_with_mixed.schedule_metrics.num_split_kv_decode_steps == 2
    assert summary_with_mixed.schedule_metrics.mean_decode_num_splits == pytest.approx(
        5.0 / 3.0
    )
    assert summary_with_mixed.schedule_metrics.num_eager_steps == 1

    summary_prefill_only = summarize_schedule(
        BatchingMethod.CONTINUOUS, [state], events[:1], 1, 0.0, 0.0
    )
    assert summary_prefill_only.schedule_metrics.num_decode_steps == 0
    assert summary_prefill_only.schedule_metrics.mean_decode_step_ms == 0.0
    assert summary_prefill_only.schedule_metrics.mean_mixed_step_ms == 0.0
    assert summary_prefill_only.schedule_metrics.host_submit_ms == pytest.approx(12.0)
    assert summary_prefill_only.schedule_metrics.mean_decode_host_submit_ms == 0.0
    assert summary_prefill_only.schedule_metrics.mean_mixed_host_submit_ms == 0.0

    # CLI print_result 打印 MIXED 单步指标与 full-and-piecewise 录制画像
    import io
    from contextlib import redirect_stdout

    class _DummyTokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return str(token_ids)

    buf = io.StringIO()
    with redirect_stdout(buf):
        print_result(
            EngineConfig(
                PagedCacheConfig(block_size=4, num_blocks=16),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(max_running_requests=4),
                cudagraph_mode=CudaGraphMode.FULL_AND_PIECEWISE,
            ),
            summary_with_mixed,
            _DummyTokenizer(),  # type: ignore[arg-type]
        )
    printed = buf.getvalue()
    assert "平均 Mixed 单步耗时: 18.00 ms（Host 提交: 1.500 ms）" in printed
    assert "mode=full-and-piecewise" in printed
    assert "batch_sizes=[1, 2, 4]" in printed
    assert "token_sizes=[1, 2, 4, 8]" in printed
    assert "segments=3" in printed
    assert "workspace=" in printed


def test_capture_model_engine_core_snapshot_and_schema_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tiny_model_config,
):
    """在纯 CPU 下模拟 CUDA Graph 录制与显存统计，验证：
    1. capture_model 先对全部 cudagraph batch size 降序 warmup，再统一起止计量 capture_ms
       / 显存增量；
    2. EngineCore 在录制完成后打 01b_paged_cudagraph_captured 快照并将画像透传至
       ScheduleResult；
    3. SchedulerCaseResult.from_runs / to_record_dict / SchedulerCaseRecord 端到端往返无
       损；
    4. CLI print_result 正确打印录制耗时与显存增量摘要。
    """
    call_log: list[tuple[str, int]] = []
    recorded_stages: list[str] = []
    mem_state = {"allocated": 100 * 1024**2, "reserved": 200 * 1024**2}

    class _FakeCudaGraphWrapper:
        def __init__(self, pool=None) -> None:
            self._pool = pool
            self._captured: dict[int, tuple[object, FullCaptureInputs]] = {}

        def warmup(self, runnable, inputs) -> None:
            call_log.append(("warmup", inputs.input_ids.shape[0]))
            # 预热期的分配不应被计入 capture 增量
            mem_state["allocated"] += 16 * 1024**2
            mem_state["reserved"] += 32 * 1024**2
            runnable(inputs)

        def capture(self, runnable, inputs) -> None:
            batch_size = inputs.input_ids.shape[0]
            call_log.append(("capture", batch_size))
            mem_state["allocated"] += 2 * 1024**2
            mem_state["reserved"] += 8 * 1024**2
            self._captured[batch_size] = (runnable, inputs)

        def replay(self, batch_size: int):
            runnable, static_inputs = self._captured[batch_size]
            return runnable(static_inputs)  # type: ignore[operator]

    import mini_infra.worker.model_runner as model_runner_mod

    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (0, 1))
    monkeypatch.setattr(model_runner_mod, "CudaGraphWrapper", _FakeCudaGraphWrapper)
    monkeypatch.setattr(
        torch.cuda, "memory_allocated", lambda _device=None: mem_state["allocated"]
    )
    monkeypatch.setattr(
        torch.cuda, "memory_reserved", lambda _device=None: mem_state["reserved"]
    )

    orig_init = ModelRunner.__init__

    def _allow_cpu_cudagraph_init(
        self,
        *args,
        cudagraph_mode="none",
        **kwargs,
    ):
        resolved_mode = CudaGraphMode.from_str(cudagraph_mode)
        orig_init(
            self,
            *args,
            cudagraph_mode="none",
            **kwargs,
        )
        self.cudagraph_mode = resolved_mode

    monkeypatch.setattr(ModelRunner, "__init__", _allow_cpu_cudagraph_init)
    monkeypatch.setattr(
        MemorySnapshotTracker,
        "record_stage",
        lambda self, stage_name, dump=True, sampling_rate=None: (
            recorded_stages.append(stage_name) or (0.0, 0.0)
        ),
    )

    engine = EngineCore(
        engine_config=EngineConfig(
            kv_cache_config=PagedCacheConfig(block_size=4, num_blocks=16),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=4, batching_policy=RaggedBatchConfig(token_budget=16)
            ),
            cudagraph_mode=CudaGraphMode.FULL_DECODE,
        ),
        model_config=tiny_model_config,
        device="cpu",
        layout=EngineLayout(
            num_blocks=16,
            max_blocks_per_req=4,
            max_running_requests=4,
        ),
    )

    # 降序先全部 warmup，再全部 capture
    assert call_log == [
        ("warmup", 4),
        ("warmup", 2),
        ("warmup", 1),
        ("capture", 4),
        ("capture", 2),
        ("capture", 1),
    ]
    assert recorded_stages[:3] == [
        "00_paged_before_pool_init",
        "01_paged_pool_allocated",
        "01b_paged_cudagraph_captured",
    ]
    assert engine.cudagraph_capture_profile is not None
    assert engine.cudagraph_capture_profile.captured_batch_sizes == (1, 2, 4)
    assert engine.cudagraph_capture_profile.capture_ms >= 0.0
    assert engine.cudagraph_capture_profile.capture_allocated_bytes == 6 * 1024**2
    assert engine.cudagraph_capture_profile.capture_reserved_bytes == 24 * 1024**2
    assert (
        engine.cudagraph_capture_profile.static_buffer_bytes
        == engine.worker.model_runner.input_batch.static_buffer_bytes
    )

    requests = make_requests([[1, 2, 3, 4], [5, 6, 7]], [3, 2])
    run_res = engine.run(requests, stop_on_eos=False)
    assert run_res.cudagraph_capture_profile == engine.cudagraph_capture_profile

    # SchedulerCaseResult -> record dict -> Pydantic SchedulerCaseRecord 端到端校验
    case_key = CaseKey(
        workload_id="cg_unit",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=4,
        block_size=4,
        num_blocks=16,
    )
    workload_profile = WorkloadProfile.from_requests(case_key.workload_id, requests)
    case_res = SchedulerCaseResult.from_runs(
        case_key, workload_profile, [run_res, run_res]
    )
    assert case_res.cudagraph_capture_profile == engine.cudagraph_capture_profile
    assert "capture " in case_res.format_summary()
    record = SchedulerCaseRecord.model_validate(case_res.to_record_dict())
    assert record.schedule.mean_decode_step_ms is not None
    assert record.schedule.mean_decode_step_ms.mean == pytest.approx(
        run_res.schedule_metrics.mean_decode_step_ms
    )
    assert record.schedule.host_submit_ms is not None
    assert record.schedule.host_submit_ms.mean == pytest.approx(
        run_res.schedule_metrics.host_submit_ms
    )
    assert record.schedule.mean_decode_host_submit_ms is not None
    assert record.schedule.mean_decode_host_submit_ms.mean == pytest.approx(
        run_res.schedule_metrics.mean_decode_host_submit_ms
    )
    assert run_res.schedule_metrics.host_submit_ms > 0.0
    assert run_res.schedule_metrics.mean_decode_host_submit_ms > 0.0
    assert record.cudagraph_capture_profile is not None
    assert record.cudagraph_capture_profile.captured_batch_sizes == [1, 2, 4]
    assert record.cudagraph_capture_profile.capture_allocated_bytes == 6 * 1024**2
    assert record.cudagraph_capture_profile.capture_reserved_bytes == 24 * 1024**2
    assert (
        record.cudagraph_capture_profile.static_buffer_bytes
        == engine.worker.model_runner.input_batch.static_buffer_bytes
    )

    # CLI print_result 输出录制摘要
    class _DummyTokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return str(token_ids)

    cfg = EngineConfig(
        PagedCacheConfig(block_size=4, num_blocks=16),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=4),
        cudagraph_mode=CudaGraphMode.FULL_DECODE,
    )
    print_result(cfg, run_res, _DummyTokenizer())  # type: ignore[arg-type]
    stdout = capsys.readouterr().out
    assert "CUDA Graph 录制:" in stdout
    assert "static_buffer=" in stdout
    assert "Host 提交:" in stdout


@pytest.mark.parametrize(
    ("num_sequences", "max_running_requests", "expected"),
    [
        (5, 4, (3, 4)),  # 默认配置：3 不在 (1, 2, 4) 中 -> 触发 3 -> 4 padded decode
        (5, 6, (5, 6)),  # 5 -> 6
        (5, 8, (5, 8)),  # 5 -> 8
        (5, 3, (3, 3)),  # 1/2/3 全在桶中，回落取满并发
        (2, 4, (2, 2)),  # 仅 2 条请求，1/2 均在桶中
        (1, 1, (1, 1)),
    ],
)
def test_select_padded_decode_batch_sizes(
    num_sequences: int, max_running_requests: int, expected: tuple[int, int]
):
    assert (
        _select_padded_decode_batch_sizes(num_sequences, max_running_requests) == expected
    )


def _enable_cpu_fake_cudagraph(
    monkeypatch: pytest.MonkeyPatch,
    call_log: list[tuple[str, str, int]] | None = None,
    pools_seen: list[tuple[int, int] | None] | None = None,
) -> None:
    """在 CPU 单测中放行 ModelRunner(cudagraph_mode!=none)，并以可执行真实段逻辑的替身替
    代 CudaGraphWrapper / PiecewiseCudaGraphWrapper。"""
    import mini_infra.worker.model_runner as model_runner_mod

    fake_pool_counter = [0]

    def _fake_pool_handle() -> tuple[int, int]:
        fake_pool_counter[0] += 1
        return (0, fake_pool_counter[0])

    class _FakeCudaGraphWrapper:
        def __init__(self, pool=None) -> None:
            if pools_seen is not None:
                pools_seen.append(pool)
            self._captured: dict[int, tuple[object, FullCaptureInputs]] = {}

        def warmup(self, runnable, inputs) -> None:
            if call_log is not None:
                call_log.append(("warmup", "full", inputs.input_ids.shape[0]))
            runnable(inputs)

        def capture(self, runnable, inputs) -> None:
            batch_size = inputs.input_ids.shape[0]
            if call_log is not None:
                call_log.append(("capture", "full", batch_size))
            self._captured[batch_size] = (runnable, inputs)

        def replay(self, batch_size: int):
            runnable, static_inputs = self._captured[batch_size]
            return runnable(static_inputs)  # type: ignore[operator]

    class _FakePiecewiseCudaGraphWrapper:
        def __init__(
            self,
            max_tokens: int,
            *,
            num_layers: int,
            hidden_size: int,
            num_heads: int,
            num_kv_heads: int,
            head_dim: int,
            layer_scalings,
            dtype: torch.dtype,
            device: torch.device,
            pool=None,
        ) -> None:
            if pools_seen is not None:
                pools_seen.append(pool)
            self._num_layers = num_layers
            self._layer_scalings = tuple(layer_scalings)
            self._workspace = _PiecewiseWorkspace(
                max_tokens,
                hidden_size=hidden_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                dtype=dtype,
                device=device,
            )
            self._captured: dict[int, tuple[torch.nn.Module, PiecewiseCaptureInputs]] = {}

        @property
        def num_segments(self) -> int:
            return self._num_layers + 1

        @property
        def workspace_bytes(self) -> int:
            return self._workspace.size_bytes

        def warmup(
            self,
            model: torch.nn.Module,
            inputs: PiecewiseCaptureInputs,
        ) -> None:
            num_tokens = inputs.input_ids.shape[0]
            if call_log is not None:
                call_log.append(("warmup", "piecewise", num_tokens))
            backbone = model.model
            _run_piecewise_segment_0(backbone, inputs, self._workspace)
            for layer_idx in range(self._num_layers - 1):
                _run_piecewise_middle_segment(
                    backbone, layer_idx, self._workspace, num_tokens
                )
            _run_piecewise_final_segment(backbone, self._workspace, num_tokens)

        def capture(
            self,
            model: torch.nn.Module,
            inputs: PiecewiseCaptureInputs,
        ) -> None:
            num_tokens = inputs.input_ids.shape[0]
            if call_log is not None:
                call_log.append(("capture", "piecewise", num_tokens))
            # 记录静态视图引用（真实 CUDA Graph 同样绑定该静态地址）
            self._captured[num_tokens] = (model, inputs)

        def replay(
            self,
            num_padded_tokens: int,
            attn_metadata,
            attn_backend,
            kv_pools,
        ) -> torch.Tensor:
            model, static_inputs = self._captured[num_padded_tokens]
            backbone = model.model
            ws = self._workspace
            num_actual_tokens = attn_metadata.slot_mapping.shape[0]
            q_view = ws.query[:num_actual_tokens]
            k_view = ws.key[:num_actual_tokens]
            v_view = ws.value[:num_actual_tokens]
            attn_out_view = ws.attn_output[:num_actual_tokens]
            _run_piecewise_segment_0(backbone, static_inputs, ws)
            for layer_idx in range(self._num_layers):
                attn_backend.forward(
                    q_view,
                    k_view,
                    v_view,
                    kv_pools[layer_idx],
                    attn_metadata,
                    self._layer_scalings[layer_idx],
                    out=attn_out_view,
                )
                if layer_idx < self._num_layers - 1:
                    _run_piecewise_middle_segment(
                        backbone, layer_idx, ws, num_padded_tokens
                    )
                else:
                    _run_piecewise_final_segment(backbone, ws, num_padded_tokens)
            return ws.hidden_states[:num_actual_tokens]

    orig_init = ModelRunner.__init__

    def _allow_cpu_cudagraph_init(
        self,
        *args,
        cudagraph_mode="none",
        **kwargs,
    ):
        resolved_mode = CudaGraphMode.from_str(cudagraph_mode)
        orig_init(
            self,
            *args,
            cudagraph_mode="none",
            **kwargs,
        )
        self.cudagraph_mode = resolved_mode

    monkeypatch.setattr(torch.cuda, "graph_pool_handle", _fake_pool_handle)
    monkeypatch.setattr(model_runner_mod, "CudaGraphWrapper", _FakeCudaGraphWrapper)
    monkeypatch.setattr(
        model_runner_mod, "PiecewiseCudaGraphWrapper", _FakePiecewiseCudaGraphWrapper
    )
    monkeypatch.setattr(ModelRunner, "__init__", _allow_cpu_cudagraph_init)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device=None: 0)


def test_cudagraph_backbone_decouples_lm_head_for_partial_sampling(
    diverse_model_config,
    monkeypatch: pytest.MonkeyPatch,
):
    """骨干 CUDA Graph 与图外 compute_logits 解耦：单 Token 部分采样与全不采样步均重放图并
    精确匹配 eager。"""
    _enable_cpu_fake_cudagraph(monkeypatch)
    eager_runner = ModelRunner(
        diverse_model_config, "cpu", block_size=4, cudagraph_mode="none"
    )
    graph_runner = ModelRunner(
        diverse_model_config, "cpu", block_size=4, cudagraph_mode="full-decode"
    )
    for runner in (eager_runner, graph_runner):
        runner.initialize_input_batch(
            max_blocks_per_req=4, max_num_reqs=4, max_num_tokens=16
        )
        runner.initialize_kv_cache(num_blocks=12)
    graph_runner.capture_model()

    with torch.inference_mode():
        prefill_inputs = [
            SeqInput(0, [1, 2, 3], start_pos=0),
            SeqInput(1, [4, 5], start_pos=0),
            SeqInput(2, [6], start_pos=0),
        ]
        init_update = BlockTableUpdate(
            new_blocks_by_batch_slot=[(0, [1, 2]), (1, [3, 4]), (2, [5, 6])]
        )
        eager_runner.execute_model(prefill_inputs, block_table_update=init_update)
        graph_runner.execute_model(prefill_inputs, block_table_update=init_update)

        # 3 -> 4 padded decode，但仅 slot 0 与 slot 2 采样（slot 1 为不采样单 Token
        # chunk）
        partial_inputs = [
            SeqInput(0, [10], start_pos=3, num_sampled_tokens=1),
            SeqInput(1, [11], start_pos=2, num_sampled_tokens=0),
            SeqInput(2, [12], start_pos=1, num_sampled_tokens=1),
        ]
        eager_out = eager_runner.execute_model(partial_inputs, should_capture_logits=True)
        graph_out = graph_runner.execute_model(partial_inputs, should_capture_logits=True)
        assert eager_out.captured_logits is not None
        assert graph_out.captured_logits is not None
        assert graph_out.captured_logits.shape == (2, diverse_model_config.vocab_size)
        assert graph_out.next_tokens == eager_out.next_tokens
        torch.testing.assert_close(
            graph_out.captured_logits, eager_out.captured_logits, atol=1e-5, rtol=0
        )

        # 全不采样单 Token 步同样走骨干图，图外返回空 logits 与空 next_tokens
        none_sampled_inputs = [
            SeqInput(0, [13], start_pos=4, num_sampled_tokens=0),
            SeqInput(1, [14], start_pos=3, num_sampled_tokens=0),
            SeqInput(2, [15], start_pos=2, num_sampled_tokens=0),
        ]
        none_out = graph_runner.execute_model(
            none_sampled_inputs, should_capture_logits=True
        )
        assert none_out.next_tokens == []
        assert none_out.captured_logits is not None
        assert none_out.captured_logits.shape == (0, diverse_model_config.vocab_size)


def test_pairwise_runner_check_kv_and_isolation(
    diverse_model_config,
    monkeypatch: pytest.MonkeyPatch,
):
    """通过公开入口 PairwisePagedRunner.check_kv_and_isolation 验证 KV 误差与隔离校验不漏
    报、不误报。"""
    _enable_cpu_fake_cudagraph(monkeypatch)
    # block_size=4, num_blocks=6 (block 0 为 null block，空闲队 [1..5])；max_num_reqs=4 触
    # 发 3 -> 4 padded decode。
    pairwise_runner = PairwisePagedRunner(
        diverse_model_config,
        "cpu",
        block_size=4,
        num_blocks=6,
        max_blocks_per_req=4,
        max_num_reqs=4,
        max_num_tokens=32,
        attention_backend="eager",
    )
    pairwise_runner.capture()
    # Prefill 分配块 [1, 2, 3]，2 步 Decode 后：
    # - slot 0: prompt 3 + decode 2 -> written_len=5，块 [1, 4]（末块 4 尾部 offset 1..3
    #   未写）
    # - slot 1: prompt 1 + decode 2 -> written_len=3，块 [2]（末块 2 尾部 offset 3 未写）
    # - slot 2: prompt 2 + decode 2 -> written_len=4，块 [3]（写满）
    # - block 5 未分配（哨兵块）；slot 3 从未使用；block 0 offset 0 已被 3 -> 4 伪序列写入
    pairwise_runner.prefill({0: [1, 2, 3], 1: [4], 2: [5, 6]})
    pairwise_runner.decode([0, 1, 2])
    pairwise_runner.decode([0, 1, 2])

    clean = pairwise_runner.check_kv_and_isolation()
    assert clean.is_kv_finite
    assert clean.max_kv_error <= 1e-5
    assert clean.max_kv_rel_error <= 1e-5
    assert clean.is_pool_isolated
    assert clean.is_padding_rows_trimmed
    assert clean.is_inactive_batch_slots_isolated

    graph_pools = pairwise_runner.graph_runner._require_block_cache().kv_pools
    slot_0_blocks = pairwise_runner.manager.block_table(0)  # (1, 4)
    sentinel_block_id = 5

    # 1. 整池比对覆盖所有物理 slot（Prompt 区与 Decode 区扰动、以及 slot 0 的 NaN 均能捕
    #    获；slot 0 有限值放行）
    orig_prompt_val = graph_pools[0][0][slot_0_blocks[0], 0, 0, 0].item()
    graph_pools[0][0][slot_0_blocks[0], 0, 0, 0] = orig_prompt_val + 0.5
    assert pairwise_runner.check_kv_and_isolation().max_kv_error == pytest.approx(
        0.5, abs=1e-5
    )
    graph_pools[0][0][slot_0_blocks[0], 0, 0, 0] = orig_prompt_val

    orig_decode_val = graph_pools[1][1][slot_0_blocks[-1], 0, 0, 0].item()
    graph_pools[1][1][slot_0_blocks[-1], 0, 0, 0] = orig_decode_val + 1e-3
    drifted = pairwise_runner.check_kv_and_isolation()
    assert drifted.is_kv_finite
    assert drifted.max_kv_error == pytest.approx(1e-3, abs=1e-5)
    graph_pools[1][1][slot_0_blocks[-1], 0, 0, 0] = orig_decode_val

    # slot 0（null block offset 0）允许写入任意有限值，但 NaN 必须被 is_kv_finite 拦截
    orig_pad_val = graph_pools[0][0][0, 0, 0, 0].item()
    graph_pools[0][0][0, 0, 0, 0] = orig_pad_val + 42.0
    pad_ok = pairwise_runner.check_kv_and_isolation()
    assert pad_ok.is_kv_finite and pad_ok.is_pool_isolated
    assert pad_ok.max_kv_error == clean.max_kv_error
    graph_pools[0][0][0, 0, 0, 0] = float("nan")
    assert not pairwise_runner.check_kv_and_isolation().is_kv_finite
    graph_pools[0][0][0, 0, 0, 0] = orig_pad_val

    # 2. 空白物理 slot 隔离：未分配哨兵块 / 活跃末块未写尾部 / null block 非 0 偏移越界写
    #    脏均判 False
    for coords in (
        (0, 0, sentinel_block_id, 0),
        (1, 1, slot_0_blocks[-1], 2),
        (0, 0, 0, 1),
    ):
        layer_idx, kv_idx, block_id, offset = coords
        graph_pools[layer_idx][kv_idx][block_id, offset, 0, 0] = 1.0
        assert not pairwise_runner.check_kv_and_isolation().is_pool_isolated
        graph_pools[layer_idx][kv_idx][block_id, offset, 0, 0] = 0.0

    # 3. 未使用 batch slot 的常驻块表被污染时 is_inactive_batch_slots_isolated 判 False
    block_tables_by_batch_slot_gpu = (
        pairwise_runner.graph_runner.input_batch._block_tables_by_batch_slot.gpu
    )
    block_tables_by_batch_slot_gpu[3, 0] = 1
    assert not pairwise_runner.check_kv_and_isolation().is_inactive_batch_slots_isolated
    block_tables_by_batch_slot_gpu[3, 0] = 0

    # 4. 退场后回收复用块（双侧尾部残留相同历史 K/V）：直接整池比对零误报
    pairwise_runner.step(
        prompts_by_batch_slot={0: [10, 11, 12, 13, 14]},
        decode_batch_slots=[1, 2],
        retired_batch_slots=(0,),
    )
    reused_last_block = pairwise_runner.manager.block_table(0)[-1]
    assert reused_last_block == slot_0_blocks[0]
    assert bool(graph_pools[0][0][reused_last_block, 1:].any().item())
    recycled_report = pairwise_runner.check_kv_and_isolation()
    assert recycled_report.is_pool_isolated
    assert recycled_report.max_kv_error <= 1e-5

    # 5. 纯 piecewise 模式下连 null block slot 0 也必须保持全零（不跳过 slot 0）
    with torch.inference_mode():
        pw_pairwise = PairwisePagedRunner(
            diverse_model_config,
            "cpu",
            block_size=4,
            num_blocks=6,
            max_blocks_per_req=4,
            max_num_reqs=4,
            max_num_tokens=32,
            attention_backend="eager",
            cudagraph_mode=CudaGraphMode.PIECEWISE,
        )
        pw_pairwise.capture()
        pw_pairwise.prefill({0: [1, 2, 3], 1: [4], 2: [5, 6]})
        pw_pairwise.decode([0, 1, 2])
        assert pw_pairwise.check_kv_and_isolation().is_pool_isolated
        pw_pools = pw_pairwise.graph_runner._require_block_cache().kv_pools
        pw_pools[0][0][0, 0, 0, 0] = 1.0
        assert not pw_pairwise.check_kv_and_isolation().is_pool_isolated
        pw_pools[0][0][0, 0, 0, 0] = 0.0


def test_parity_case_pass_predicates():
    runner_ok = RunnerParityCase(
        attention_backend="flash",
        cudagraph_mode=CudaGraphMode.FULL_DECODE.value,
        active_batch_size=3,
        padded_batch_size=4,
        num_decode_steps=4,
        is_tokens_matched=True,
        is_finite=True,
        max_step_logit_error=1e-6,
        max_decode_logit_error=1e-6,
        max_kv_error=1e-6,
        max_kv_rel_error=1e-6,
        is_pool_isolated=True,
        is_padding_rows_trimmed=True,
        is_inactive_batch_slots_isolated=True,
        step_max_logit_errors=(1e-6,) * 4,
    )
    assert runner_ok.is_passed("float32", 1e-4)
    assert runner_ok.is_passed("bfloat16", 1e-4)
    # 高幅值 Key 下纯绝对误差略超 1e-4 但归一化相对误差 <= 1e-4 应通过；归一化相对误差超标
    # 应拒绝
    high_mag_ok = RunnerParityCase(
        **{
            **runner_ok.__dict__,
            "max_kv_error": 1.5e-4,
            "max_kv_rel_error": 5e-5,
        }
    )
    assert high_mag_ok.is_passed("float32", 1e-4)
    # float32 拒绝 KV 归一化误差超标；bfloat16 容忍数值误差但仍拒绝非有限、padding row 泄
    # 漏或隔离破坏
    kv_drift = RunnerParityCase(
        **{
            **runner_ok.__dict__,
            "max_kv_error": 1e-3,
            "max_kv_rel_error": 1e-3,
        }
    )
    assert not kv_drift.is_passed("float32", 1e-4)
    assert kv_drift.is_passed("bfloat16", 1e-4)
    pool_leak = RunnerParityCase(**{**runner_ok.__dict__, "is_pool_isolated": False})
    assert not pool_leak.is_passed("float32", 1e-4)
    assert not pool_leak.is_passed("bfloat16", 1e-4)
    pad_leak = RunnerParityCase(
        **{**runner_ok.__dict__, "is_padding_rows_trimmed": False}
    )
    assert not pad_leak.is_passed("float32", 1e-4)
    assert not pad_leak.is_passed("bfloat16", 1e-4)

    sched_ok = SchedulerParityCase(
        attention_backend="flash",
        batching_policy="ragged-batch(token_budget=64)",
        is_tokens_matched=True,
        max_first_token_logit_error=0.0,
        num_cudagraph_decode_steps=10,
        decode_batch_sizes=(1, 2, 3, 4),
    )
    assert sched_ok.is_passed("float32", 1e-4)
    assert not SchedulerParityCase(
        **{**sched_ok.__dict__, "is_tokens_matched": False}
    ).is_passed("float32", 1e-4)


def test_run_compare_cuda_graph_end_to_end_on_cpu(
    diverse_model_config,
    monkeypatch: pytest.MonkeyPatch,
):
    """在纯 CPU 下端到端驱动 run_compare_cuda_graph（覆盖 PairwisePagedRunner 3 -> 4 +
    ragged-batch 调度集成）。"""
    _enable_cpu_fake_cudagraph(monkeypatch)

    sequences = [
        [1, 2, 3],
        [4, 5, 6, 7, 8],
        [9, 10, 11, 12],
        [13, 14],
        [15, 16, 17],
    ]
    result = run_compare_cuda_graph(
        diverse_model_config,
        "cpu",
        sequences,
        budgets=[7, 6, 5, 3, 6],
        arrivals=[0.0, 0.0, 1.0, 1.0, 2.0],
        block_size=4,
        max_running_requests=4,
        token_budget=16,
        attention_backend="eager",
    )
    assert result["is_passed_float32"]
    assert result["is_passed_low_precision"]
    assert result["tokens_match"]
    runner_cases = result["runner_cases"]
    assert [c["cudagraph_mode"] for c in runner_cases] == [
        "full-decode",
        "piecewise",
        "full-and-piecewise",
    ]
    for runner_case in runner_cases:
        assert runner_case["active_batch_size"] == 3
        assert runner_case["padded_batch_size"] == 4
        assert runner_case["num_decode_steps"] == 5
        assert runner_case["is_pool_isolated"]
        assert runner_case["is_padding_rows_trimmed"]
        assert runner_case["is_inactive_batch_slots_isolated"]
        assert runner_case["max_decode_logit_error"] <= 1e-5
        assert runner_case["max_step_logit_error"] <= 1e-5
        assert runner_case["max_kv_error"] <= 1e-5
    scheduler_cases = result["scheduler_cases"]
    assert [c["cudagraph_mode"] for c in scheduler_cases] == [
        "full-decode",
        "piecewise",
        "full-and-piecewise",
    ]
    for sched_case in scheduler_cases:
        assert sched_case["is_tokens_matched"]
        assert sched_case["num_cudagraph_decode_steps"] > 0
        assert sched_case["num_mixed_steps"] > 0


def test_cudagraph_mode_and_predicates():
    assert tuple(CudaGraphMode) == (
        CudaGraphMode.NONE,
        CudaGraphMode.FULL_DECODE,
        CudaGraphMode.PIECEWISE,
        CudaGraphMode.FULL_AND_PIECEWISE,
    )
    assert tuple(m.value for m in CudaGraphMode) == (
        "none",
        "full-decode",
        "piecewise",
        "full-and-piecewise",
    )

    assert not CudaGraphMode.NONE.has_full
    assert CudaGraphMode.FULL_DECODE.has_full
    assert not CudaGraphMode.PIECEWISE.has_full
    assert CudaGraphMode.FULL_AND_PIECEWISE.has_full

    assert not CudaGraphMode.NONE.has_piecewise
    assert not CudaGraphMode.FULL_DECODE.has_piecewise
    assert CudaGraphMode.PIECEWISE.has_piecewise
    assert CudaGraphMode.FULL_AND_PIECEWISE.has_piecewise

    assert CudaGraphMode.from_str(None) is CudaGraphMode.NONE
    for mode in CudaGraphMode:
        assert CudaGraphMode.from_str(mode) is mode
        assert CudaGraphMode.from_str(mode.value) is mode
    with pytest.raises(ValueError, match="未知 cudagraph mode"):
        CudaGraphMode.from_str("enabled")


@pytest.mark.parametrize(
    ("max_num_tokens", "expected"),
    [
        (1, (1,)),
        (3, (1, 2, 3)),
        (10, (1, 2, 4, 8, 10)),
        (64, (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64)),
        (
            512,
            (
                1,
                2,
                4,
                *range(8, 65, 8),
                *range(80, 257, 16),
                *range(320, 513, 64),
            ),
        ),
        (
            1024,
            (
                1,
                2,
                4,
                *range(8, 65, 8),
                *range(80, 257, 16),
                *range(320, 513, 64),
                *range(640, 1025, 128),
            ),
        ),
    ],
)
def test_dispatcher_piecewise_token_sizes(max_num_tokens: int, expected: tuple[int, ...]):
    dispatcher = CudaGraphDispatcher.from_mode(
        "piecewise", max_num_reqs=1, max_num_tokens=max_num_tokens
    )
    assert dispatcher.batch_sizes == ()
    assert dispatcher.token_sizes == expected


def test_dispatcher_piecewise_token_sizes_cap_and_guard():
    capped = CudaGraphDispatcher.from_mode(
        "piecewise", max_num_reqs=1, max_num_tokens=2048
    ).token_sizes
    assert len(capped) == 31
    assert capped[-1] == 1024
    with pytest.raises(ValueError, match="max_num_tokens"):
        CudaGraphDispatcher.from_mode("piecewise", max_num_reqs=1, max_num_tokens=0)


def test_dispatcher_flags_and_capture_plan():
    """验证 CudaGraphDispatcher.has_full / has_piecewise 与统一降序 capture_plan。"""
    none_d = CudaGraphDispatcher.from_mode(
        CudaGraphMode.NONE, max_num_reqs=4, max_num_tokens=8
    )
    assert not none_d.has_full and not none_d.has_piecewise
    assert none_d.capture_plan() == ()

    full_d = CudaGraphDispatcher.from_mode(
        CudaGraphMode.FULL_DECODE, max_num_reqs=4, max_num_tokens=8
    )
    assert full_d.has_full and not full_d.has_piecewise
    assert full_d.capture_plan() == (
        (CudaGraphMode.FULL_DECODE, 4),
        (CudaGraphMode.FULL_DECODE, 2),
        (CudaGraphMode.FULL_DECODE, 1),
    )

    pw_d = CudaGraphDispatcher.from_mode(
        CudaGraphMode.PIECEWISE, max_num_reqs=4, max_num_tokens=8
    )
    assert not pw_d.has_full and pw_d.has_piecewise
    assert pw_d.capture_plan() == (
        (CudaGraphMode.PIECEWISE, 8),
        (CudaGraphMode.PIECEWISE, 4),
        (CudaGraphMode.PIECEWISE, 2),
        (CudaGraphMode.PIECEWISE, 1),
    )

    both_d = CudaGraphDispatcher.from_mode(
        CudaGraphMode.FULL_AND_PIECEWISE, max_num_reqs=4, max_num_tokens=8
    )
    assert both_d.has_full and both_d.has_piecewise
    assert both_d.capture_plan() == (
        (CudaGraphMode.PIECEWISE, 8),
        (CudaGraphMode.PIECEWISE, 4),
        (CudaGraphMode.FULL_DECODE, 4),
        (CudaGraphMode.PIECEWISE, 2),
        (CudaGraphMode.FULL_DECODE, 2),
        (CudaGraphMode.PIECEWISE, 1),
        (CudaGraphMode.FULL_DECODE, 1),
    )


def test_input_batch_three_way_dispatch_and_piecewise_static_ptrs():
    """验证 CudaGraphDispatcher + InputBatch 的 full / piecewise / eager 三态分派、紧凑
    Attention 布局与静态基址一致。"""
    batch = _make_batch()
    dispatcher = CudaGraphDispatcher(
        batch_sizes=(1, 2),
        token_sizes=(1, 2, 4, 8),
        max_num_reqs=4,
        max_num_tokens=32,
    )
    _prepare_dispatched(
        batch,
        dispatcher,
        [
            SeqInput(0, [1, 2], start_pos=0),
            SeqInput(1, [3], start_pos=0),
            SeqInput(2, [4], start_pos=0),
        ],
        block_table_update=BlockTableUpdate(
            new_blocks_by_batch_slot=[(0, [1]), (1, [2]), (2, [3])]
        ),
    )

    # 1. 纯单 Token 且 num_seqs <= max_batch -> 优先命中 full
    full_step = _prepare_dispatched(
        batch,
        dispatcher,
        [SeqInput(0, [5], start_pos=2), SeqInput(1, [6], start_pos=1)],
    )
    assert full_step.cudagraph_mode is CudaGraphMode.FULL_DECODE
    assert full_step.num_actual_tokens == 2
    assert tuple(full_step.raw_attn_metadata.block_tables.shape) == (2, 5)

    # 2. MIXED 且 num_actual_tokens=5 <= 8 -> 命中 piecewise（补齐至 8，Attention 紧凑）
    mixed_step = _prepare_dispatched(
        batch,
        dispatcher,
        [SeqInput(0, [7], start_pos=3), SeqInput(1, [8, 9, 10, 11], start_pos=0)],
    )
    assert mixed_step.cudagraph_mode is CudaGraphMode.PIECEWISE
    assert mixed_step.num_actual_tokens == 5
    assert mixed_step.input_ids.tolist() == [7, 8, 9, 10, 11, 0, 0, 0]
    assert mixed_step.position_ids.tolist() == [3, 0, 1, 2, 3, 0, 0, 0]
    assert mixed_step.raw_attn_metadata.slot_mapping.shape == (5,)
    assert tuple(mixed_step.raw_attn_metadata.block_tables.shape) == (2, 1)
    assert mixed_step.logits_indices.tolist() == [0, 4]

    dummy_pw = batch.prepare_dummy_piecewise(8)
    assert isinstance(dummy_pw, PiecewiseCaptureInputs)
    assert dummy_pw.input_ids.shape == (8,)
    assert dummy_pw.position_ids.shape == (8,)
    assert dummy_pw.input_ids.data_ptr() == mixed_step.input_ids.data_ptr()
    assert dummy_pw.position_ids.data_ptr() == mixed_step.position_ids.data_ptr()
    assert dummy_pw.input_ids.tolist() == [0] * 8
    assert dummy_pw.position_ids.tolist() == [0] * 8

    # 3. 纯单 Token 但 num_seqs=3 超出 max_batch=2，可落入 piecewise（补齐至 4）
    decode_fallback_pw = _prepare_dispatched(
        batch,
        dispatcher,
        [
            SeqInput(0, [12], start_pos=3),
            SeqInput(1, [13], start_pos=1),
            SeqInput(2, [14], start_pos=1),
        ],
    )
    assert decode_fallback_pw.cudagraph_mode is CudaGraphMode.PIECEWISE
    assert decode_fallback_pw.num_actual_tokens == 3
    assert decode_fallback_pw.input_ids.shape == (4,)
    assert decode_fallback_pw.raw_attn_metadata.slot_mapping.shape == (3,)

    # 4. 超出最大 cudagraph token size（9 > 8）回落 eager
    eager_step = _prepare_dispatched(
        batch,
        dispatcher,
        [SeqInput(0, list(range(1, 10)), start_pos=0)],
        block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(0, [4, 5])]),
    )
    assert eager_step.cudagraph_mode is CudaGraphMode.NONE
    assert eager_step.num_actual_tokens == 9
    assert eager_step.input_ids.shape == (9,)

    # 5. 纯 piecewise 模式（无 batch_sizes）：单 Token Decode 也走 piecewise
    pw_only = _make_batch()
    pw_dispatcher = CudaGraphDispatcher(token_sizes=(1, 2, 4), max_num_tokens=32)
    _prepare_dispatched(
        pw_only,
        pw_dispatcher,
        [SeqInput(0, [1, 2], start_pos=0)],
        block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(0, [1])]),
    )
    pw_decode = _prepare_dispatched(
        pw_only, pw_dispatcher, [SeqInput(0, [3], start_pos=2)]
    )
    assert pw_decode.cudagraph_mode is CudaGraphMode.PIECEWISE
    assert pw_decode.num_actual_tokens == 1
    assert tuple(pw_decode.raw_attn_metadata.block_tables.shape) == (1, 1)

    for bad_sizes in ((2, 1), (1, 1, 2), (0, 4), (1, 33)):
        with pytest.raises(ValueError, match="cudagraph_token_sizes"):
            CudaGraphDispatcher(token_sizes=bad_sizes, max_num_tokens=32)
    with pytest.raises(ValueError, match="num_tokens"):
        batch.prepare_dummy_piecewise(33)
    with pytest.raises(ValueError, match="max_query_len"):
        batch.prepare_step(
            [SeqInput(0, [1, 2], start_pos=0)],
            cudagraph_mode=CudaGraphMode.FULL_DECODE,
            padded_num_tokens=2,
        )
    with pytest.raises(ValueError, match="单步"):
        batch.prepare_step(
            [SeqInput(0, [1], start_pos=0)],
            cudagraph_mode=CudaGraphMode.FULL_AND_PIECEWISE,
            padded_num_tokens=1,
        )


@pytest.mark.parametrize("mode", ["piecewise", "full-and-piecewise"])
def test_piecewise_and_full_and_piecewise_capture_order_and_cpu_parity(
    diverse_model_config,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
):
    """在 CPU 下以真实段逻辑替身验证共享 graph pool、统一降序录制与 Prefill/Chunked/MIXED
    数值等价。"""
    call_log: list[tuple[str, str, int]] = []
    pools_seen: list[tuple[int, int] | None] = []
    _enable_cpu_fake_cudagraph(monkeypatch, call_log=call_log, pools_seen=pools_seen)

    eager_runner = ModelRunner(
        diverse_model_config, "cpu", block_size=4, cudagraph_mode="none"
    )
    graph_runner = ModelRunner(
        diverse_model_config,
        "cpu",
        block_size=4,
        cudagraph_mode=mode,  # type: ignore[arg-type]
    )
    for runner in (eager_runner, graph_runner):
        runner.initialize_input_batch(
            max_blocks_per_req=4, max_num_reqs=4, max_num_tokens=16
        )
        runner.initialize_kv_cache(num_blocks=16)

    profile = graph_runner.capture_model()
    assert profile.cudagraph_mode == mode
    assert profile.piecewise is not None
    assert profile.piecewise.captured_token_sizes == (1, 2, 4, 8, 16)
    assert (
        profile.piecewise.num_segments
        == diverse_model_config.arch_config.num_hidden_layers + 1
    )
    assert profile.piecewise.workspace_bytes > 0

    if mode == "full-and-piecewise":
        assert profile.captured_batch_sizes == (1, 2, 4)
        # Full 与 Piecewise 共享同一个 graph pool 句柄
        assert len(pools_seen) == 2 and pools_seen[0] == pools_seen[1]
        expected_order = [
            ("piecewise", 16),
            ("piecewise", 8),
            ("piecewise", 4),
            ("full", 4),
            ("piecewise", 2),
            ("full", 2),
            ("piecewise", 1),
            ("full", 1),
        ]
    else:
        assert profile.captured_batch_sizes == ()
        assert len(pools_seen) == 1
        expected_order = [
            ("piecewise", 16),
            ("piecewise", 8),
            ("piecewise", 4),
            ("piecewise", 2),
            ("piecewise", 1),
        ]
    assert call_log == [
        *[("warmup", kind, size) for kind, size in expected_order],
        *[("capture", kind, size) for kind, size in expected_order],
    ]

    with torch.inference_mode():
        # 1. Chunked Prefill（不采样中间块，5 tokens -> 补齐到 8）
        chunk_inputs = [
            SeqInput(0, [1, 2, 3], start_pos=0, num_sampled_tokens=0),
            SeqInput(1, [4, 5], start_pos=0, num_sampled_tokens=1),
        ]
        blocks_1 = BlockTableUpdate(new_blocks_by_batch_slot=[(0, (1, 2)), (1, (3, 4))])
        e1 = eager_runner.execute_model(
            chunk_inputs, block_table_update=blocks_1, should_capture_logits=True
        )
        g1 = graph_runner.execute_model(
            chunk_inputs, block_table_update=blocks_1, should_capture_logits=True
        )
        assert g1.next_tokens == e1.next_tokens
        assert e1.captured_logits is not None and g1.captured_logits is not None
        torch.testing.assert_close(
            g1.captured_logits, e1.captured_logits, atol=1e-5, rtol=0
        )

        # 2. MIXED（1 条 Decode + 1 条尾块 Prefill chunk，共 4 tokens -> 恰好命中 4）
        mixed_inputs = [
            SeqInput(1, [e1.next_tokens[0]], start_pos=2, num_sampled_tokens=1),
            SeqInput(0, [6, 7, 8], start_pos=3, num_sampled_tokens=1),
        ]
        e2 = eager_runner.execute_model(mixed_inputs, should_capture_logits=True)
        g2 = graph_runner.execute_model(mixed_inputs, should_capture_logits=True)
        assert g2.next_tokens == e2.next_tokens
        assert e2.captured_logits is not None and g2.captured_logits is not None
        torch.testing.assert_close(
            g2.captured_logits, e2.captured_logits, atol=1e-5, rtol=0
        )

        # 3. 纯 Decode（2 条请求：full-and-piecewise 走 full，piecewise 走 piecewise）
        decode_inputs = [
            SeqInput(0, [e2.next_tokens[1]], start_pos=6, num_sampled_tokens=1),
            SeqInput(1, [e2.next_tokens[0]], start_pos=3, num_sampled_tokens=1),
        ]
        e3 = eager_runner.execute_model(decode_inputs, should_capture_logits=True)
        g3 = graph_runner.execute_model(decode_inputs, should_capture_logits=True)
        assert g3.next_tokens == e3.next_tokens
        assert e3.captured_logits is not None and g3.captured_logits is not None
        torch.testing.assert_close(
            g3.captured_logits, e3.captured_logits, atol=1e-5, rtol=0
        )


def test_cudagraph_capture_record_backward_compat_with_legacy_dict():
    """历史 v0.12.0/v0.13.0 JSON 不含 piecewise 字段时可无损反序列化并回落默认值。"""
    legacy_payload = {
        "captured_batch_sizes": [1, 2, 4, 8],
        "capture_ms": 215.4,
        "capture_allocated_bytes": 1024,
        "capture_reserved_bytes": 4096,
        "static_buffer_bytes": 8192,
    }
    record = CudaGraphCaptureRecord.model_validate(legacy_payload)
    assert record.cudagraph_mode == "full-decode"
    assert record.captured_batch_sizes == [1, 2, 4, 8]
    assert record.piecewise is None

    pw_profile = CudaGraphCaptureProfile(
        cudagraph_mode=CudaGraphMode.PIECEWISE,
        capture_ms=123.4,
        capture_allocated_bytes=512,
        capture_reserved_bytes=2048,
        static_buffer_bytes=4096,
        piecewise=PiecewiseCaptureProfile(
            captured_token_sizes=(1, 2, 4, 8),
            num_segments=3,
            workspace_bytes=16384,
        ),
    )
    pw_record = CudaGraphCaptureRecord.model_validate(pw_profile.to_dict())
    assert pw_record.cudagraph_mode == "piecewise"
    assert pw_record.piecewise == PiecewiseCaptureRecord(
        captured_token_sizes=[1, 2, 4, 8],
        num_segments=3,
        workspace_bytes=16384,
    )


def test_cudagraph_capture_stream_reuse_sync_and_passthrough(
    monkeypatch: pytest.MonkeyPatch,
):
    """验证 cudagraph_capture_stream 进程级单流复用、进出 wait_stream 同步、CPU 无操作，
    以及 CudaGraphWrapper.capture 在上下文内外透传 stream 的行为。"""
    import contextlib

    import mini_infra.worker.cuda_graph as cuda_graph_mod

    # 1. 非 CUDA 设备无操作
    with cuda_graph_mod.cudagraph_capture_stream(torch.device("cpu")) as cpu_stream:
        assert cpu_stream is None

    # 2. 模拟 CUDA 设备验证单流复用、双向 wait_stream 与 capture 透传
    events: list[tuple[str, str, str]] = []
    created_streams: list[object] = []

    class _FakeStream:
        def __init__(self, device=None, *, name: str | None = None) -> None:
            self.device = device
            self.device_index = 0
            self.name = name or f"capture-{len(created_streams)}"
            if name is None:
                created_streams.append(self)

        def wait_stream(self, other: "_FakeStream") -> None:
            events.append(("wait_stream", self.name, other.name))

    default_stream = _FakeStream(name="default")
    active_stream = [default_stream]
    captured_streams: list[object] = []

    @contextlib.contextmanager
    def _fake_stream_ctx(stream: _FakeStream):
        prev = active_stream[0]
        active_stream[0] = stream
        try:
            yield
        finally:
            active_stream[0] = prev

    @contextlib.contextmanager
    def _fake_graph_ctx(_graph, *, pool=None, stream=None):
        del pool
        captured_streams.append(stream)
        yield

    monkeypatch.setattr(cuda_graph_mod, "_CAPTURE_STREAMS_BY_DEVICE", {})
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: active_stream[0])
    monkeypatch.setattr(torch.cuda, "default_stream", lambda _dev=None: default_stream)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (0, 1))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: object())
    monkeypatch.setattr(torch.cuda, "graph", _fake_graph_ctx)
    monkeypatch.setattr(cuda_graph_mod, "weak_ref_tensor", lambda t: t)

    cuda_dev = torch.device("cuda", 0)
    batch = _make_batch()
    dummy = batch.prepare_dummy_full_decode(1)
    wrapper = cuda_graph_mod.CudaGraphWrapper()

    # 上下文内：复用同一条 capture stream，capture 透传该流
    with cuda_graph_mod.cudagraph_capture_stream(cuda_dev) as s1:
        assert s1 is created_streams[0]
        assert active_stream[0] is s1
        wrapper.capture(lambda inp: torch.zeros((inp.input_ids.shape[0], 4)), dummy)

    # 二次进入同一设备：复用同一流实例，不新建流
    with cuda_graph_mod.cudagraph_capture_stream(cuda_dev) as s2:
        assert s2 is s1
    assert len(created_streams) == 1
    assert active_stream[0] is default_stream
    assert events == [
        ("wait_stream", "capture-0", "default"),
        ("wait_stream", "default", "capture-0"),
        ("wait_stream", "capture-0", "default"),
        ("wait_stream", "default", "capture-0"),
    ]

    # 上下文外（默认流上直接调用 capture）：透传 stream=None 回落 PyTorch 默认录制流
    wrapper.capture(lambda inp: torch.zeros((inp.input_ids.shape[0], 4)), dummy)
    assert captured_streams == [s1, None]
