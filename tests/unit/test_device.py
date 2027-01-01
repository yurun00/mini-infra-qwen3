"""Unit tests for device synchronization and step latency utilities."""

import time
from unittest.mock import MagicMock, patch

import torch

from mini_infra.device import (
    PendingStepLatencies,
    StagedStepTimer,
    StepTimer,
    StepTimings,
    synchronize,
)


def test_synchronize_cpu():
    cpu_device = torch.device("cpu")
    # Should be a no-op and not raise
    synchronize(cpu_device)


def test_step_timer_cpu():
    device = torch.device("cpu")
    with StepTimer(device) as timer:
        time.sleep(0.005)

    assert timer.elapsed_ms > 0.0
    assert timer.host_submit_ms == timer.elapsed_ms


def test_step_timer_cuda_mock():
    cuda_device = torch.device("cuda:0")

    mock_start = MagicMock()
    mock_end = MagicMock()
    mock_start.elapsed_time.return_value = 12.34
    # 验证 host_submit_ms 严格在末尾 synchronize() 之前结算，不受设备同步等待时间污染。
    call_order: list[str] = []

    def fake_sync(_device):
        call_order.append("sync")
        if len(call_order) == 2:
            time.sleep(0.015)

    with (
        patch("torch.cuda.synchronize", side_effect=fake_sync) as mock_sync,
        patch("torch.cuda.Event", side_effect=[mock_start, mock_end]),
    ):
        with StepTimer(cuda_device) as timer:
            time.sleep(0.002)

        assert timer.elapsed_ms == 12.34
        assert 1.0 <= timer.host_submit_ms < 12.0
        assert mock_start.record.called
        assert mock_end.record.called
        assert mock_sync.call_count == 2


def test_staged_step_timer_cpu():
    timer = StagedStepTimer(torch.device("cpu"))
    timer.start_prepare()
    time.sleep(0.003)
    timer.start_model()
    time.sleep(0.004)
    timings = timer.finish()

    assert isinstance(timings, StepTimings)
    assert timings.prepare_ms > 0.0
    assert timings.model_ms > 0.0
    assert timings.host_submit_ms == timings.model_ms


def test_staged_step_timer_cuda_mock():
    cuda_device = torch.device("cuda:0")
    prep_start = MagicMock()
    prep_end = MagicMock()
    model_start = MagicMock()
    model_end = MagicMock()
    prep_start.elapsed_time.side_effect = [0.25, 0.15]
    model_start.elapsed_time.side_effect = [7.5, 8.0]

    def fake_event_sync():
        # 模拟步尾计算流事件同步等待，验证 host_submit_ms 严格在 synchronize() 之前结算。
        time.sleep(0.015)

    model_end.synchronize.side_effect = fake_event_sync

    with (
        patch("torch.cuda.synchronize") as mock_device_sync,
        patch(
            "torch.cuda.Event",
            side_effect=[prep_start, prep_end, model_start, model_end],
        ) as mock_event,
    ):
        timer = StagedStepTimer(cuda_device)
        assert mock_event.call_count == 4

        # 连续跑 2 步：复用同一组 4 个 Event，每步仅同步 model_end（不阻塞其他流）
        for expected_prepare_ms, expected_model_ms in ((0.25, 7.5), (0.15, 8.0)):
            sync_before = model_end.synchronize.call_count
            timer.start_prepare()
            timer.start_model()
            assert model_end.synchronize.call_count == sync_before
            time.sleep(0.002)
            timings = timer.finish()
            assert model_end.synchronize.call_count == sync_before + 1
            assert mock_device_sync.call_count == 0
            assert timings.prepare_ms == expected_prepare_ms
            assert timings.model_ms == expected_model_ms
            assert 1.0 <= timings.host_submit_ms < 12.0

        assert mock_event.call_count == 4
        assert prep_start.record.call_count == 2
        assert prep_end.record.call_count == 2
        assert model_start.record.call_count == 2
        assert model_end.record.call_count == 2
        prep_start.elapsed_time.assert_called_with(prep_end)
        model_start.elapsed_time.assert_called_with(model_end)


def test_staged_step_timer_on_before_model_excludes_callback_time():
    """验证 start_model(on_before_model=...) 在 prepare 结束打点之后、model 起点打点之前
    执行，既不污染 prepare_ms，也不污染 model_ms 与 host_submit_ms。"""
    # 1. CPU 路径
    cpu_timer = StagedStepTimer(torch.device("cpu"))
    cpu_timer.start_prepare()
    time.sleep(0.002)
    cpu_timer.start_model(on_before_model=lambda: time.sleep(0.02))
    time.sleep(0.002)
    cpu_timings = cpu_timer.finish()
    assert cpu_timings.prepare_ms < 15.0
    assert cpu_timings.model_ms < 15.0
    assert cpu_timings.host_submit_ms < 15.0

    # 2. CUDA 路径：复用预分配的 4 个 Event，回调严格落在 prep_end 与 model_start 之间
    cuda_device = torch.device("cuda:0")
    prep_start = MagicMock()
    prep_end = MagicMock()
    model_start = MagicMock()
    model_end = MagicMock()
    prep_start.elapsed_time.side_effect = [0.12, 0.08]
    model_start.elapsed_time.side_effect = [7.0, 6.5]
    order: list[str] = []
    prep_end.record.side_effect = lambda: order.append("prep_end")
    model_start.record.side_effect = lambda: order.append("model_start")

    with patch(
        "torch.cuda.Event",
        side_effect=[prep_start, prep_end, model_start, model_end],
    ) as mock_event:
        timer = StagedStepTimer(cuda_device)
        timer.start_prepare()
        timer.start_model(on_before_model=lambda: (order.append("cb"), time.sleep(0.015)))
        time.sleep(0.002)
        t1 = timer.finish()
        assert order == ["prep_end", "cb", "model_start"]
        assert t1.prepare_ms == 0.12
        assert t1.model_ms == 7.0
        assert t1.host_submit_ms < 12.0
        prep_start.elapsed_time.assert_called_with(prep_end)

        # 下一步不传回调同样复用同一组 4 个 Event
        order.clear()
        timer.start_prepare()
        timer.start_model()
        t2 = timer.finish()
        assert order == ["prep_end", "model_start"]
        assert t2.prepare_ms == 0.08
        assert t2.model_ms == 6.5
        assert mock_event.call_count == 4
        assert prep_end.record.call_count == 2
        prep_start.elapsed_time.assert_called_with(prep_end)


def test_pending_step_latencies_cpu():
    device = torch.device("cpu")
    collector = PendingStepLatencies(device)

    # Empty settle
    assert collector.settle() == []

    # Record 3 steps
    for _ in range(3):
        with collector.measure_step():
            time.sleep(0.002)

    latencies = collector.settle()
    assert len(latencies) == 3
    assert all(lat > 0.0 for lat in latencies)

    # Internal list is cleared
    assert collector.settle() == []


def test_pending_step_latencies_cuda_mock():
    cuda_device = torch.device("cuda:0")
    collector = PendingStepLatencies(cuda_device)

    # Empty settle
    assert collector.settle() == []

    events = []
    for _ in range(2):
        s = MagicMock()
        e = MagicMock()
        s.elapsed_time.return_value = 5.67
        events.extend([s, e])

    with (
        patch("torch.cuda.synchronize") as mock_sync,
        patch("torch.cuda.Event", side_effect=events),
    ):
        for _ in range(2):
            with collector.measure_step():
                pass

        latencies = collector.settle()
        assert latencies == [5.67, 5.67]
        mock_sync.assert_called_once_with(cuda_device)
        assert collector.settle() == []
