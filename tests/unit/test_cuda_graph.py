"""Decode CUDA Graph 的 CPU 侧单元测试：cudagraph batch size 分桶、InputBatch padded
decode 布局与入口守卫。

CUDA Graph 录制 / 重放本身需要 GPU，见 tests/gpu/parity/test_cuda_graph_parity.py。
"""

import pytest
import torch

from mini_infra.bench.cases import CaseKey
from mini_infra.bench.result.schema import SchedulerCaseRecord
from mini_infra.bench.scheduler.results import SchedulerCaseResult
from mini_infra.cli.commands.run import print_result
from mini_infra.core import (
    BatchingMethod,
    PagedCacheConfig,
    Request,
    RequestState,
    RequestStatus,
    SchedulePhase,
    SchedulerConfig,
    make_requests,
)
from mini_infra.engine import (
    CudaGraphCaptureProfile,
    EngineConfig,
    EngineCore,
    ScheduleEvent,
    compute_host_submit_reduction,
    estimate_capture_break_even_decode_steps,
    summarize_schedule,
)
from mini_infra.engine.metrics import summarize_repeated_cudagraph_capture_profiles
from mini_infra.profiling import MemorySnapshotTracker
from mini_infra.verification.parity._pairwise_paged_runner import PairwisePagedRunner
from mini_infra.verification.parity.compare_cuda_graph import (
    DecodeParityCase,
    SchedulerParityCase,
    _select_padded_decode_batch_sizes,
    run_compare_cuda_graph,
)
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
    与 prepare_dummy_decode(4) 同形、同 stride、同基址（录制 / 重放地址一致）。"""
    batch = _make_batch()
    batch.prepare_step(
        [
            SeqInput(0, [1, 2, 3, 4, 5], start_pos=0),
            SeqInput(1, [6, 7], start_pos=0),
            SeqInput(2, [8, 9, 10], start_pos=0),
        ],
        new_blocks_by_batch_slot=[(0, [3, 7]), (1, [2]), (2, [5])],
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

    dummy = batch.prepare_dummy_decode(4)
    assert dummy.is_cudagraph_batch
    assert _backbone_static_ptrs(dummy) == _backbone_static_ptrs(decode)
    assert decode.logits_indices.data_ptr() == batch.logits_indices_gpu.data_ptr()
    assert dummy.raw_attn_metadata.block_tables.shape == meta.block_tables.shape
    assert dummy.raw_attn_metadata.block_tables.stride() == meta.block_tables.stride()
    assert dummy.input_ids.tolist() == [0, 0, 0, 0]
    assert dummy.raw_attn_metadata.slot_mapping.tolist() == [0, 0, 0, 0]
    assert dummy.raw_attn_metadata.context_lens.tolist() == [1, 1, 1, 1]
    assert dummy.raw_attn_metadata.query_start_loc.tolist() == [0, 1, 2, 3, 4]
    assert dummy.logits_indices.tolist() == []

    # 恰为 cudagraph batch size 时无需伪序列，仍走 cudagraph 布局
    exact = batch.prepare_step(
        [SeqInput(0, [14], start_pos=6), SeqInput(2, [15], start_pos=4)],
        retired_batch_slots=[1],
        new_blocks_by_batch_slot=[(2, [6])],
    )
    assert exact.is_cudagraph_batch
    assert exact.input_ids.tolist() == [14, 15]
    assert exact.raw_attn_metadata.block_tables.tolist() == [
        [3, 7, 0, 0, 0],
        [5, 6, 0, 0, 0],
    ]


def test_non_uniform_decode_steps_keep_compact_eager_layout():
    """混批 / 超出最大 cudagraph batch size / 未启用分桶时回落 eager；单 Token 部分采样仍
    可走骨干图。"""
    batch = _make_batch(cudagraph_batch_sizes=(1, 2))
    batch.prepare_step(
        [SeqInput(0, [1, 2], start_pos=0), SeqInput(1, [3], start_pos=0)],
        new_blocks_by_batch_slot=[(0, [1]), (1, [2]), (2, [3])],
    )

    mixed = batch.prepare_step(
        [SeqInput(0, [4], start_pos=2), SeqInput(1, [5, 6], start_pos=1)]
    )
    assert not mixed.is_cudagraph_batch
    assert tuple(mixed.raw_attn_metadata.block_tables.shape) == (2, 1)

    # lm_head 在图外按 logits_indices 执行，故含不采样项的纯单 Token 步仍走骨干 cudagraph
    unsampled = batch.prepare_step(
        [
            SeqInput(0, [7], start_pos=3),
            SeqInput(1, [8], start_pos=3, num_sampled_tokens=0),
        ]
    )
    assert unsampled.is_cudagraph_batch
    assert unsampled.logits_indices.tolist() == [0]
    assert tuple(unsampled.raw_attn_metadata.block_tables.shape) == (2, 5)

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
    disabled.prepare_step(
        [SeqInput(0, [1], start_pos=0)], new_blocks_by_batch_slot=[(0, [1])]
    )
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
        "captured_batch_sizes": [1, 2, 4],
        "capture_ms": 120.0,
        "capture_allocated_bytes": 2048,
        "capture_reserved_bytes": 4 * 1024**2,
        "static_buffer_bytes": 8192,
    }

    mismatch = CudaGraphCaptureProfile(
        captured_batch_sizes=(1, 2),
        capture_ms=90.0,
        static_buffer_bytes=8192,
    )
    with pytest.raises(AssertionError, match="identical static configuration"):
        summarize_repeated_cudagraph_capture_profiles([p1, mismatch])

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
            num_active_requests=1,
            num_generated_tokens=1,
            num_scheduled_tokens=1,
            step_ms=10.0,
            model_ms=9.0,
            cache_management_ms=1.0,
            scheduler_ms=0.1,
            live_kv_cache_bytes=0,
            host_submit_ms=0.4,
        ),
        ScheduleEvent(
            phase=SchedulePhase.DECODE,
            admitted_request_ids=(),
            finished_request_ids=(0,),
            physical_batch_size=1,
            num_active_requests=1,
            num_generated_tokens=1,
            num_scheduled_tokens=1,
            step_ms=14.0,
            model_ms=13.0,
            cache_management_ms=1.0,
            scheduler_ms=0.1,
            live_kv_cache_bytes=0,
            host_submit_ms=0.6,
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
    assert summary_with_decode.schedule_metrics.host_submit_ms == pytest.approx(13.0)
    assert (
        summary_with_decode.schedule_metrics.mean_decode_host_submit_ms
        == pytest.approx(0.5)
    )

    summary_prefill_only = summarize_schedule(
        BatchingMethod.CONTINUOUS, [state], events[:1], 1, 0.0, 0.0
    )
    assert summary_prefill_only.schedule_metrics.num_decode_steps == 0
    assert summary_prefill_only.schedule_metrics.mean_decode_step_ms == 0.0
    assert summary_prefill_only.schedule_metrics.host_submit_ms == pytest.approx(12.0)
    assert summary_prefill_only.schedule_metrics.mean_decode_host_submit_ms == 0.0


def test_capture_model_engine_core_snapshot_and_schema_roundtrip(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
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
        def warmup(self, runnable, inputs) -> None:
            call_log.append(("warmup", inputs.input_ids.shape[0]))
            # 预热期的分配不应被计入 capture 增量
            mem_state["allocated"] += 16 * 1024**2
            mem_state["reserved"] += 32 * 1024**2
            runnable(inputs)

        def capture(self, runnable, inputs) -> None:
            call_log.append(("capture", inputs.input_ids.shape[0]))
            mem_state["allocated"] += 2 * 1024**2
            mem_state["reserved"] += 8 * 1024**2
            self._last_runnable = runnable

        def __call__(self, inputs):
            return self._last_runnable(inputs)

    import mini_infra.worker.paged_runner as paged_runner_mod

    monkeypatch.setattr(paged_runner_mod, "CudaGraphWrapper", _FakeCudaGraphWrapper)
    monkeypatch.setattr(
        torch.cuda, "memory_allocated", lambda _device=None: mem_state["allocated"]
    )
    monkeypatch.setattr(
        torch.cuda, "memory_reserved", lambda _device=None: mem_state["reserved"]
    )

    orig_init = PagedRunner.__init__

    def _allow_cpu_cudagraph_init(
        self,
        model,
        block_size,
        pad_token_id=0,
        attention_backend="eager",
        *,
        is_cudagraph_enabled=False,
    ):
        orig_init(
            self,
            model,
            block_size,
            pad_token_id,
            attention_backend,
            is_cudagraph_enabled=False,
        )
        self.is_cudagraph_enabled = is_cudagraph_enabled

    monkeypatch.setattr(PagedRunner, "__init__", _allow_cpu_cudagraph_init)
    monkeypatch.setattr(
        MemorySnapshotTracker,
        "record_stage",
        lambda self, stage_name, dump=True, sampling_rate=None: (
            recorded_stages.append(stage_name) or (0.0, 0.0)
        ),
    )

    model = build_tiny_model()
    engine = EngineCore(
        model=model,
        num_blocks=16,
        max_blocks_per_req=4,
        max_running_requests=4,
        paged_cache_config=PagedCacheConfig(block_size=4, num_blocks=16),
        scheduler_config=SchedulerConfig(max_running_requests=4),
        batching_method=BatchingMethod.CONTINUOUS,
        is_cudagraph_enabled=True,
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
        == engine.runner.input_batch.static_buffer_bytes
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
    case_res = SchedulerCaseResult.from_runs(case_key, [run_res, run_res])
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
        == engine.runner.input_batch.static_buffer_bytes
    )

    # CLI print_result 输出录制摘要
    class _DummyTokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return str(token_ids)

    cfg = EngineConfig(
        PagedCacheConfig(block_size=4, num_blocks=16),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=4),
        is_cudagraph_enabled=True,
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


def _enable_cpu_fake_cudagraph(monkeypatch: pytest.MonkeyPatch) -> None:
    """在 CPU 单测中放行 PagedRunner(is_cudagraph_enabled=True) 并以直接调用替身替代真实
    CUDA Graph。"""
    import mini_infra.worker.paged_runner as paged_runner_mod

    class _FakeCudaGraphWrapper:
        def warmup(self, runnable, inputs) -> None:
            runnable(inputs)

        def capture(self, runnable, inputs) -> None:
            self._runnable = runnable

        def __call__(self, inputs):
            return self._runnable(inputs)

    orig_init = PagedRunner.__init__

    def _allow_cpu_cudagraph_init(
        self,
        model,
        block_size,
        pad_token_id=0,
        attention_backend="eager",
        *,
        is_cudagraph_enabled=False,
    ):
        orig_init(
            self,
            model,
            block_size,
            pad_token_id,
            attention_backend,
            is_cudagraph_enabled=False,
        )
        self.is_cudagraph_enabled = is_cudagraph_enabled

    monkeypatch.setattr(paged_runner_mod, "CudaGraphWrapper", _FakeCudaGraphWrapper)
    monkeypatch.setattr(PagedRunner, "__init__", _allow_cpu_cudagraph_init)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device=None: 0)


def test_cudagraph_backbone_decouples_lm_head_for_partial_sampling(
    diverse_model: torch.nn.Module,
    monkeypatch: pytest.MonkeyPatch,
):
    """骨干 CUDA Graph 与图外 compute_logits 解耦：单 Token 部分采样与全不采样步均重放图并
    精确匹配 eager。"""
    _enable_cpu_fake_cudagraph(monkeypatch)
    eager_runner = PagedRunner(diverse_model, block_size=4, is_cudagraph_enabled=False)
    graph_runner = PagedRunner(diverse_model, block_size=4, is_cudagraph_enabled=True)
    for runner in (eager_runner, graph_runner):
        runner.initialize_input_batch(max_blocks_per_req=4, max_num_reqs=4)
        runner.initialize_kv_cache(num_blocks=12)
    graph_runner.capture_model()

    with torch.inference_mode():
        prefill_inputs = [
            SeqInput(0, [1, 2, 3], start_pos=0),
            SeqInput(1, [4, 5], start_pos=0),
            SeqInput(2, [6], start_pos=0),
        ]
        init_blocks = [(0, [1, 2]), (1, [3, 4]), (2, [5, 6])]
        eager_runner.execute_model(prefill_inputs, new_blocks_by_batch_slot=init_blocks)
        graph_runner.execute_model(prefill_inputs, new_blocks_by_batch_slot=init_blocks)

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
        assert graph_out.captured_logits.shape == (2, diverse_model.config.vocab_size)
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
        assert none_out.captured_logits.shape == (0, diverse_model.config.vocab_size)


def test_pairwise_runner_check_kv_and_isolation(
    diverse_model: torch.nn.Module,
    monkeypatch: pytest.MonkeyPatch,
):
    """通过公开入口 PairwisePagedRunner.check_kv_and_isolation 验证 KV 误差与隔离校验不漏
    报、不误报。"""
    _enable_cpu_fake_cudagraph(monkeypatch)
    # block_size=4, num_blocks=6 (block 0 为 null block，空闲队 [1..5])；max_num_reqs=4 触
    # 发 3 -> 4 padded decode。
    pairwise_runner = PairwisePagedRunner(
        diverse_model,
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


def test_parity_case_pass_predicates():
    decode_ok = DecodeParityCase(
        attention_backend="flash",
        active_batch_size=3,
        padded_batch_size=4,
        num_decode_steps=4,
        is_tokens_matched=True,
        is_finite=True,
        max_decode_logit_error=1e-6,
        max_decode_kv_error=1e-6,
        max_decode_kv_rel_error=1e-6,
        is_pool_isolated=True,
        is_padding_rows_trimmed=True,
        is_inactive_batch_slots_isolated=True,
        step_max_logit_errors=(1e-6,) * 4,
    )
    assert decode_ok.is_passed("float32", 1e-4)
    assert decode_ok.is_passed("bfloat16", 1e-4)
    # 高幅值 Key 下纯绝对误差略超 1e-4 但归一化相对误差 <= 1e-4 应通过；归一化相对误差超标
    # 应拒绝
    high_mag_ok = DecodeParityCase(
        **{
            **decode_ok.__dict__,
            "max_decode_kv_error": 1.5e-4,
            "max_decode_kv_rel_error": 5e-5,
        }
    )
    assert high_mag_ok.is_passed("float32", 1e-4)
    # float32 拒绝 KV 归一化误差超标；bfloat16 容忍数值误差但仍拒绝非有限、padding row 泄
    # 漏或隔离破坏
    kv_drift = DecodeParityCase(
        **{
            **decode_ok.__dict__,
            "max_decode_kv_error": 1e-3,
            "max_decode_kv_rel_error": 1e-3,
        }
    )
    assert not kv_drift.is_passed("float32", 1e-4)
    assert kv_drift.is_passed("bfloat16", 1e-4)
    pool_leak = DecodeParityCase(**{**decode_ok.__dict__, "is_pool_isolated": False})
    assert not pool_leak.is_passed("float32", 1e-4)
    assert not pool_leak.is_passed("bfloat16", 1e-4)
    pad_leak = DecodeParityCase(
        **{**decode_ok.__dict__, "is_padding_rows_trimmed": False}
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
    diverse_model: torch.nn.Module,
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
        diverse_model,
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
    decode_case = result["decode_case"]
    assert decode_case["active_batch_size"] == 3
    assert decode_case["padded_batch_size"] == 4
    assert decode_case["num_decode_steps"] == 4
    assert decode_case["is_pool_isolated"]
    assert decode_case["is_padding_rows_trimmed"]
    assert decode_case["is_inactive_batch_slots_isolated"]
    assert decode_case["max_decode_logit_error"] <= 1e-5
    assert decode_case["max_decode_kv_error"] <= 1e-5
    assert result["scheduler_case"]["is_tokens_matched"]
    assert result["scheduler_case"]["num_cudagraph_decode_steps"] > 0
