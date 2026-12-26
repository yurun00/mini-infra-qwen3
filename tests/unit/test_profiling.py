"""单元测试：算子性能剖析 (profiling) 与在 generate() 中可选启用剖析。"""

from dataclasses import FrozenInstanceError, is_dataclass
from types import SimpleNamespace

import pytest
import torch

from mini_infra.bench.cases import BenchmarkCase, ProfilingMode, WorkloadProfile
from mini_infra.bench.lockstep.run_case import run_case
from mini_infra.config import (
    BatchingMethod,
    DenseCacheConfig,
    EngineConfig,
    NoCacheConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
)
from mini_infra.core import (
    Request,
    make_requests,
)
from mini_infra.engine import EngineCore, EngineLayout
from mini_infra.entrypoints import GenerationOptions, generate
from mini_infra.profiling import (
    KERNEL_CATEGORIES,
    MODULE_SCOPES,
    NULL_PROFILER,
    BaseProfiler,
    CpuEvent,
    CudaProfiler,
    CudaRuntimeEvent,
    KernelInfo,
    LaunchProfile,
    MemorySnapshotTracker,
    NullProfiler,
    OpLatencyBreakdown,
    ProfilerConfig,
    TorchProfiler,
    create_profiler,
    install_scope_hooks,
    kernel_category,
    merge_op_latency_breakdowns,
    parse_launch_profile,
    profile_scope,
)
from mini_infra.verification.smoke import build_tiny_model


def test_kernel_categories_and_scopes_definitions():
    assert len(KERNEL_CATEGORIES) > 0
    assert "Qwen3Attention" in MODULE_SCOPES
    assert MODULE_SCOPES["Qwen3Attention"] == "attention_block"
    assert is_dataclass(OpLatencyBreakdown)
    assert is_dataclass(KernelInfo)


def test_kernel_category():
    assert kernel_category("aten::mm") == "gemm"
    assert kernel_category("cublasLt_matmul") == "gemm"
    assert kernel_category("aten::scaled_dot_product_attention") == "attention"
    assert kernel_category("flash_attn_fwd") == "attention"
    assert kernel_category("aten::softmax") == "softmax"
    assert kernel_category("rms_norm_kernel") == "norm"
    assert kernel_category("reduce_kernel_sum") == "reduce"
    assert kernel_category("aten::embedding") == "memory"
    assert kernel_category("aten::copy_") == "memory"
    assert kernel_category("aten::silu") == "elementwise"
    assert kernel_category("unknown_custom_op") == "other"


def test_install_scope_hooks():
    model = build_tiny_model()
    handles = install_scope_hooks(model)
    try:
        assert len(handles) > 0
    finally:
        for h in handles:
            h.remove()


def test_generate_without_profile(tiny_model_config):
    config = EngineConfig()
    ids = torch.tensor([[1, 2, 3]])

    res = generate(
        config,
        tiny_model_config,
        "cpu",
        ids,
        max_new_tokens=2,
        options=GenerationOptions(),
    )
    assert res.op_breakdown is None
    assert res.padded_output_tokens().shape == (1, 2)


def test_generate_with_profile(tiny_model_config):
    config = EngineConfig()
    ids = torch.tensor([[1, 2, 3]])

    res_no_prof = generate(
        config,
        tiny_model_config,
        "cpu",
        ids,
        max_new_tokens=3,
        options=GenerationOptions(),
    )
    res_prof = generate(
        config,
        tiny_model_config,
        "cpu",
        ids,
        max_new_tokens=3,
        options=GenerationOptions(profiler_config=ProfilerConfig(report_top_kernels=5)),
    )

    # 1. 验证生成 Token 结果一致
    assert torch.equal(
        res_no_prof.padded_output_tokens(), res_prof.padded_output_tokens()
    )

    # 2. 验证 profiling 结构
    assert res_prof.op_breakdown is not None
    assert is_dataclass(res_prof.op_breakdown)
    assert isinstance(res_prof.op_breakdown.total_ms, int | float)
    assert res_prof.op_breakdown.total_ms > 0
    assert isinstance(res_prof.op_breakdown.top_kernels, list)
    assert isinstance(res_prof.op_breakdown.time_share_by_kernel_category, dict)
    assert isinstance(res_prof.op_breakdown.time_share_by_module, dict)

    assert len(res_prof.op_breakdown.top_kernels) <= 5
    for item in res_prof.op_breakdown.top_kernels:
        assert is_dataclass(item)
        assert hasattr(item, "name")
        assert hasattr(item, "category")
        assert hasattr(item, "cuda_ms")
        assert hasattr(item, "share")
        assert hasattr(item, "calls")

    # 3. 验证强类型属性访问与不可变性 (frozen)
    with pytest.raises(FrozenInstanceError):
        res_prof.op_breakdown.total_ms = 999.0  # type: ignore[misc]


def test_generate_profile_breakdown(tiny_model_config):
    config = EngineConfig()
    ids = torch.tensor([[1, 2, 3]])

    res = generate(
        config,
        tiny_model_config,
        "cpu",
        ids,
        max_new_tokens=2,
        options=GenerationOptions(profiler_config=ProfilerConfig(report_top_kernels=3)),
    )
    breakdown = res.op_breakdown
    assert breakdown is not None
    assert is_dataclass(breakdown)
    assert isinstance(breakdown.total_ms, int | float)
    assert isinstance(breakdown.top_kernels, list)
    assert isinstance(breakdown.time_share_by_kernel_category, dict)
    assert isinstance(breakdown.time_share_by_module, dict)
    assert len(breakdown.top_kernels) <= 3


def test_generate_with_batching_and_profile(tiny_model_config):
    config = EngineConfig(batching_method=BatchingMethod.FIXED)
    prompts = torch.tensor([[1, 2, 3], [4, 5, 0]])

    res = generate(
        config,
        tiny_model_config,
        "cpu",
        prompts,
        max_new_tokens=2,
        options=GenerationOptions(profiler_config=ProfilerConfig()),
    )
    assert res.op_breakdown is not None
    assert res.batch_size == 2
    assert res.padded_output_tokens().shape == (2, 2)


def test_profiler_config_structure_and_validation():
    default_cfg = ProfilerConfig()
    assert default_cfg.trace_dir is None
    assert default_cfg.delay_steps == 0
    assert default_cfg.max_steps is None
    assert default_cfg.record_shapes is False
    assert default_cfg.profile_memory is False
    assert default_cfg.with_stack is False
    assert default_cfg.should_install_scope_hooks is True
    assert default_cfg.report_top_kernels == 10

    trace_cfg = ProfilerConfig.for_trace()
    assert str(trace_cfg.trace_dir) == "./log"
    assert trace_cfg.record_shapes is True
    assert trace_cfg.profile_memory is True
    assert trace_cfg.with_stack is True
    assert trace_cfg.report_top_kernels == 10

    custom_cfg = ProfilerConfig.for_trace(
        "/tmp/test_tb",
        delay_steps=2,
        max_steps=4,
        record_shapes=False,
        profile_memory=False,
        should_install_scope_hooks=False,
        report_top_kernels=5,
    )
    assert str(custom_cfg.trace_dir) == "/tmp/test_tb"
    assert custom_cfg.delay_steps == 2
    assert custom_cfg.max_steps == 4
    assert custom_cfg.record_shapes is False
    assert custom_cfg.profile_memory is False
    assert custom_cfg.with_stack is True
    assert custom_cfg.should_install_scope_hooks is False
    assert custom_cfg.report_top_kernels == 5
    assert ProfilerConfig(report_top_kernels=None).report_top_kernels is None

    with pytest.raises(ValueError, match="delay_steps"):
        ProfilerConfig(delay_steps=-1)
    with pytest.raises(ValueError, match="max_steps"):
        ProfilerConfig(max_steps=0)
    with pytest.raises(ValueError, match="report_top_kernels"):
        ProfilerConfig(report_top_kernels=0)


def test_profile_with_profiler_config(tmp_path, tiny_model_config):
    config = EngineConfig()
    ids = torch.tensor([[1, 2, 3]])

    # 结构化传参：传入 ProfilerConfig 对象到 generate（为 None 时不进行剖析）
    tb_dir = tmp_path / "profiler_tb"
    prof_cfg = ProfilerConfig.for_trace(tb_dir)
    res = generate(
        config,
        tiny_model_config,
        "cpu",
        ids,
        max_new_tokens=2,
        options=GenerationOptions(profiler_config=prof_cfg),
    )

    assert res.op_breakdown is not None
    assert res.op_breakdown.total_ms > 0

    trace_files = list(tb_dir.glob("*.pt.trace.json"))
    assert len(trace_files) >= 1
    assert trace_files[0].stat().st_size > 0

    res_no_profile = generate(
        config,
        tiny_model_config,
        "cpu",
        ids,
        max_new_tokens=2,
        options=GenerationOptions(profiler_config=None),
    )
    assert res_no_profile.op_breakdown is None


def test_profiling_mode_enum():
    assert ProfilingMode.DEDICATED_PASS == "dedicated-pass"
    assert ProfilingMode.ALL_REPEATS == "all-repeats"
    assert str(ProfilingMode.DEDICATED_PASS) == "dedicated-pass"
    assert str(ProfilingMode.ALL_REPEATS) == "all-repeats"
    assert ProfilingMode("dedicated-pass") == ProfilingMode.DEDICATED_PASS
    assert ProfilingMode("all-repeats") == ProfilingMode.ALL_REPEATS
    with pytest.raises(ValueError, match="invalid-mode"):
        ProfilingMode("invalid-mode")


def test_bench_run_profiling_modes(tiny_model_config):
    # 1. 验证命令行参数解析
    from mini_infra.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        [
            "bench",
            "lockstep",
            "case",
            "--tag",
            "test",
            "--profiling-mode",
            "dedicated-pass",
        ]
    )
    assert args.profiling_mode == ProfilingMode.DEDICATED_PASS

    args = parser.parse_args(
        [
            "bench",
            "lockstep",
            "case",
            "--tag",
            "test",
            "--profiling-mode",
            "all-repeats",
        ]
    )
    assert args.profiling_mode == ProfilingMode.ALL_REPEATS

    args = parser.parse_args(["bench", "lockstep", "case", "--tag", "test"])
    assert args.profiling_mode is None

    # 验证历史参数不被支持（报错退出）
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "bench",
                "lockstep",
                "case",
                "--tag",
                "test",
                "--extra-profile-run",
            ]
        )

    # 2. 验证 run_case 执行逻辑
    device = torch.device("cpu")

    req = Request(request_idx=0, token_ids=[1, 2, 3, 4], max_new_tokens=2, arrival_ms=0.0)
    case = BenchmarkCase(
        workload_profile=WorkloadProfile.from_requests("test", (req,)),
        kv_cache_config=NoCacheConfig(),
        engine="lockstep",
    )

    # Mode 1: profiling_mode=None -> 无 op_latency_breakdown
    res_none = run_case(
        model_config=tiny_model_config,
        device=device,
        case=case,
        warmup=0,
        repeats=1,
    )
    assert res_none.op_breakdown is None
    assert "op_latency_breakdown" not in res_none.to_record_dict()

    # Mode 2: profiling_mode=DEDICATED_PASS -> 有 op_latency_breakdown
    res_extra = run_case(
        model_config=tiny_model_config,
        device=device,
        case=case,
        warmup=0,
        repeats=1,
        profiling_mode=ProfilingMode.DEDICATED_PASS,
    )
    assert res_extra.op_breakdown is not None
    assert res_extra.op_breakdown.total_ms > 0
    assert "op_latency_breakdown" in res_extra.to_record_dict()

    # Mode 3: profiling_mode=ALL_REPEATS -> 每次 repeat 均 profile，直接从 runs 中提取
    # op_latency_breakdown
    res_full = run_case(
        model_config=tiny_model_config,
        device=device,
        case=case,
        warmup=0,
        repeats=2,
        profiling_mode=ProfilingMode.ALL_REPEATS,
    )
    assert res_full.op_breakdown is not None
    assert res_full.op_breakdown.total_ms > 0
    assert "op_latency_breakdown" in res_full.to_record_dict()


def test_merge_op_latency_breakdowns():
    # 1. 空列表和单项处理
    assert merge_op_latency_breakdowns([]) is None

    b1 = OpLatencyBreakdown(
        total_ms=10.0,
        top_kernels=[
            KernelInfo(
                name="aten::mm",
                category="gemm",
                cuda_ms=6.0,
                share=0.6,
                calls=2,
            ),
            KernelInfo(
                name="aten::silu",
                category="elementwise",
                cuda_ms=4.0,
                share=0.4,
                calls=4,
            ),
        ],
        time_share_by_kernel_category={"gemm": 0.6, "elementwise": 0.4},
        time_share_by_module={"mlp_block": 0.7, "attention_block": 0.3},
    )
    assert merge_op_latency_breakdowns([b1]) == b1

    # 2. 多项聚合
    b2 = OpLatencyBreakdown(
        total_ms=20.0,
        top_kernels=[
            KernelInfo(
                name="aten::mm",
                category="gemm",
                cuda_ms=14.0,
                share=0.7,
                calls=4,
            ),
            KernelInfo(
                name="aten::softmax",
                category="softmax",
                cuda_ms=6.0,
                share=0.3,
                calls=2,
            ),
        ],
        time_share_by_kernel_category={"gemm": 0.7, "softmax": 0.3},
        time_share_by_module={"mlp_block": 0.5, "attention_block": 0.5},
    )

    merged = merge_op_latency_breakdowns([b1, b2])
    assert merged is not None
    # 累加 total_ms (10.0 + 20.0)
    assert merged.total_ms == pytest.approx(30.0)

    # 聚合 top_kernels (总调用次数与总耗时)
    kernels_dict = {k.name: k for k in merged.top_kernels}
    assert "aten::mm" in kernels_dict
    assert kernels_dict["aten::mm"].calls == 6  # 2 + 4
    assert kernels_dict["aten::mm"].cuda_ms == pytest.approx(20.0)  # 6 + 14
    assert kernels_dict["aten::silu"].calls == 4  # 4 + 0
    assert kernels_dict["aten::silu"].cuda_ms == pytest.approx(4.0)  # 4 + 0
    assert kernels_dict["aten::softmax"].calls == 2  # 0 + 2
    assert kernels_dict["aten::softmax"].cuda_ms == pytest.approx(6.0)  # 0 + 6

    # 加权聚合 time_share_by_kernel_category (b1 权重 10，b2 权重 20，总时间 30)
    # gemm: (0.6*10 + 0.7*20) / 30 = (6 + 14) / 30 = 20 / 30 ≈ 0.6667
    assert merged.time_share_by_kernel_category["gemm"] == pytest.approx(20.0 / 30.0)

    # 加权聚合 time_share_by_module
    # mlp_block: (0.7*10 + 0.5*20) / 30 = (7 + 10) / 30 = 17 / 30
    assert merged.time_share_by_module["mlp_block"] == pytest.approx(17.0 / 30.0)


def test_merge_op_latency_breakdowns_global_topk():
    """验证：即使某个 kernel 在每个单次 run 的 top_kernels 里都不在（如排在局部第 3，局部
    top=2），
    但从全量 all_kernels 聚合后，其累计耗时可以成为全局第 1 名并入选最终 top_kernels。"""
    # run 1: aten::mm (10ms), aten::silu (9ms), aten::add (8ms) -> top_kernels 只有 mm 和
    # silu
    b1 = OpLatencyBreakdown(
        total_ms=27.0,
        top_kernels=[
            KernelInfo(
                name="aten::mm",
                category="gemm",
                cuda_ms=10.0,
                share=10 / 27,
                calls=1,
            ),
            KernelInfo(
                name="aten::silu",
                category="elementwise",
                cuda_ms=9.0,
                share=9 / 27,
                calls=1,
            ),
        ],
        all_kernels=[
            KernelInfo(
                name="aten::mm",
                category="gemm",
                cuda_ms=10.0,
                share=10 / 27,
                calls=1,
            ),
            KernelInfo(
                name="aten::silu",
                category="elementwise",
                cuda_ms=9.0,
                share=9 / 27,
                calls=1,
            ),
            KernelInfo(
                name="aten::add",
                category="elementwise",
                cuda_ms=8.0,
                share=8 / 27,
                calls=1,
            ),
        ],
        time_share_by_kernel_category={"gemm": 10 / 27, "elementwise": 17 / 27},
        time_share_by_module={"mlp_block": 1.0},
    )

    # run 2: aten::bmm (10ms), aten::mul (9ms), aten::add (8ms) -> top_kernels 只有 bmm 和
    # mul
    b2 = OpLatencyBreakdown(
        total_ms=27.0,
        top_kernels=[
            KernelInfo(
                name="aten::bmm",
                category="gemm",
                cuda_ms=10.0,
                share=10 / 27,
                calls=1,
            ),
            KernelInfo(
                name="aten::mul",
                category="elementwise",
                cuda_ms=9.0,
                share=9 / 27,
                calls=1,
            ),
        ],
        all_kernels=[
            KernelInfo(
                name="aten::bmm",
                category="gemm",
                cuda_ms=10.0,
                share=10 / 27,
                calls=1,
            ),
            KernelInfo(
                name="aten::mul",
                category="elementwise",
                cuda_ms=9.0,
                share=9 / 27,
                calls=1,
            ),
            KernelInfo(
                name="aten::add",
                category="elementwise",
                cuda_ms=8.0,
                share=8 / 27,
                calls=1,
            ),
        ],
        time_share_by_kernel_category={"gemm": 10 / 27, "elementwise": 17 / 27},
        time_share_by_module={"mlp_block": 1.0},
    )

    # 聚合时请求 top=2
    merged = merge_op_latency_breakdowns([b1, b2], top=2)
    assert merged is not None
    assert merged.total_ms == pytest.approx(54.0)

    # aten::add 累计 8 + 8 = 16ms，超过 mm(10), bmm(10), silu(9), mul(9)，成为全局第 1
    # 名！
    top_names = [k.name for k in merged.top_kernels]
    assert top_names[0] == "aten::add"
    assert merged.top_kernels[0].cuda_ms == pytest.approx(16.0)
    assert merged.top_kernels[0].calls == 2
    assert merged.top_kernels[0].share == pytest.approx(16.0 / 54.0)
    assert len(merged.top_kernels) == 2
    assert len(merged.all_kernels) == 5


def test_memory_snapshot_tracker_disabled():
    tracker = MemorySnapshotTracker(enabled=False)
    assert not tracker.enabled
    alloc_mb, peak_mb = tracker.record_stage("test_stage")
    assert alloc_mb == 0.0
    assert peak_mb == 0.0


def test_memory_snapshot_tracker_sampling_rate(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 100 * 1024**2)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 200 * 1024**2)

    tracker = MemorySnapshotTracker(enabled=True)
    assert tracker.enabled

    # 1. sampling_rate 为 None 时，每次均记录
    for _ in range(3):
        alloc_mb, peak_mb = tracker.record_stage(
            "stage_none", dump=False, sampling_rate=None
        )
        assert alloc_mb == 100.0
        assert peak_mb == 200.0

    # 2. sampling_rate <= 0 时，永不记录
    for _ in range(3):
        alloc_mb, peak_mb = tracker.record_stage(
            "stage_zero", dump=False, sampling_rate=0.0
        )
        assert alloc_mb == 0.0
        assert peak_mb == 0.0

    # 3. sampling_rate = 0.5（每 2 次记录一次）：第 0 次记录，第 1 次跳过，第 2 次记录
    results = [
        tracker.record_stage("stage_ratio", dump=False, sampling_rate=0.5)[0] > 0
        for _ in range(5)
    ]
    assert results == [True, False, True, False, True]

    # 4. sampling_rate = 3（整数间隔）：第 0 次记录，第 1、2 次跳过，第 3 次记录
    results_interval = [
        tracker.record_stage("stage_stride", dump=False, sampling_rate=3)[0] > 0
        for _ in range(7)
    ]
    assert results_interval == [True, False, False, True, False, False, True]

    # 5. 不同 stage 的计数器互不影响
    assert tracker.record_stage("stage_other", dump=False, sampling_rate=3)[0] > 0


def test_parse_launch_profile_extracts_runtime_driver_and_top_cpu_events():
    """验证 parse_launch_profile 正确归类 CUDA Runtime/Driver API、过滤设备侧与 mi_scope
    事件并汇总调用数。"""
    fake_averages = [
        SimpleNamespace(
            key="cudaLaunchKernel",
            count=1850,
            self_cpu_time_total=9250.0,
            self_device_time_total=0.0,
            device_type="DeviceType.CPU",
        ),
        SimpleNamespace(
            key="cuLaunchKernel",
            count=28,
            self_cpu_time_total=420.0,
            self_device_time_total=0.0,
            device_type="DeviceType.CPU",
        ),
        SimpleNamespace(
            key="cudaGraphLaunch",
            count=1,
            self_cpu_time_total=15.0,
            self_device_time_total=0.0,
            device_type="DeviceType.CPU",
        ),
        SimpleNamespace(
            key="cudaMemcpyAsync",
            count=4,
            self_cpu_time_total=80.0,
            self_device_time_total=0.0,
            device_type="DeviceType.CPU",
        ),
        SimpleNamespace(
            key="cudaStreamSynchronize",
            count=2,
            self_cpu_time_total=300.0,
            self_device_time_total=0.0,
            device_type="DeviceType.CPU",
        ),
        SimpleNamespace(
            key="mi_scope::attention_block",
            count=28,
            self_cpu_time_total=50000.0,
            self_device_time_total=0.0,
            device_type="DeviceType.CPU",
        ),
        SimpleNamespace(
            key="aten::mm",
            count=112,
            self_cpu_time_total=1200.0,
            self_device_time_total=0.0,
            device_type="DeviceType.CPU",
        ),
        # 设备侧活动事件（即使名称含 cuda/memcpy 也不得混入 Host CUDA Runtime 列表或 Top
        # CPU）
        SimpleNamespace(
            key="cuda_memcpy_device_kernel",
            count=4,
            self_cpu_time_total=0.0,
            self_device_time_total=200.0,
            device_type="DeviceType.CUDA",
        ),
    ]
    fake_raw_events = [
        SimpleNamespace(device_type="DeviceType.CPU"),
        SimpleNamespace(device_type="DeviceType.CUDA"),
        SimpleNamespace(device_type="DeviceType.CUDA"),
        SimpleNamespace(device_type="DeviceType.CUDA"),
    ]
    fake_prof = SimpleNamespace(
        key_averages=lambda: fake_averages,
        events=lambda: fake_raw_events,
    )

    profile = parse_launch_profile(fake_prof, top_cpu=3)
    assert is_dataclass(profile)
    assert isinstance(profile, LaunchProfile)
    assert isinstance(profile.cuda_runtime_events, tuple)
    assert isinstance(profile.top_cpu_events, tuple)
    assert profile.raw_cuda_activity_event_count == 3
    assert profile.kernel_launch_calls == 1878  # 1850 + 28
    assert profile.graph_launch_calls == 1
    assert profile.memcpy_calls == 4

    runtime_names = [e.name for e in profile.cuda_runtime_events]
    assert runtime_names == [
        "cudaLaunchKernel",
        "cuLaunchKernel",
        "cudaMemcpyAsync",
        "cudaGraphLaunch",
    ]
    assert profile.cuda_runtime_events[0] == CudaRuntimeEvent(
        name="cudaLaunchKernel", calls=1850, self_cpu_ms=9.25, self_device_ms=0.0
    )

    # mi_scope::* 与 CUDA 设备事件不进入 top_cpu_events，且按 self_cpu_ms 降序截断为 3 项
    assert [e.name for e in profile.top_cpu_events] == [
        "cudaLaunchKernel",
        "aten::mm",
        "cuLaunchKernel",
    ]
    assert profile.top_cpu_events[1] == CpuEvent(
        name="aten::mm", calls=112, self_cpu_ms=1.2
    )

    serialized = profile.to_dict()
    assert serialized["kernel_launch_calls"] == 1878
    assert serialized["graph_launch_calls"] == 1
    assert serialized["memcpy_calls"] == 4
    assert serialized["raw_cuda_activity_event_count"] == 3

    with pytest.raises(FrozenInstanceError):
        profile.raw_cuda_activity_event_count = 0  # type: ignore[misc]

    # top_cpu=0 返回空元组
    assert parse_launch_profile(fake_prof, top_cpu=0).top_cpu_events == ()


def test_profile_scope_skip_scope_hooks_and_get_launch_profile():
    """验证 profile_scope 支持跳过 module scope hooks，并可通过
    TorchProfiler.get_launch_profile() 采集事件。"""
    model = build_tiny_model()
    x = torch.tensor([[1, 2, 3]])
    cpu = torch.device("cpu")

    # 1. model=None：仅开 Profiler，不挂 scope hooks
    with profile_scope(device=cpu) as profiler_no_model, torch.inference_mode():
        model.model.embed_tokens(x)
    launch_no_model = profiler_no_model.get_launch_profile(top_cpu=5)
    assert launch_no_model is not None
    assert launch_no_model.cuda_runtime_events == ()
    assert launch_no_model.raw_cuda_activity_event_count == 0
    assert len(launch_no_model.top_cpu_events) > 0
    assert all(
        not e.name.startswith("mi_scope::") for e in launch_no_model.top_cpu_events
    )
    assert all(
        not e.key.startswith("mi_scope::") for e in profiler_no_model.prof.key_averages()
    )

    # 2. 传入 model 但在 ProfilerConfig 中显式关闭 should_install_scope_hooks：不得注册
    #    mi_scope::*
    with (
        profile_scope(
            model,
            device=cpu,
            config=ProfilerConfig(should_install_scope_hooks=False),
        ) as profiler_no_hooks,
        torch.inference_mode(),
    ):
        model.model.embed_tokens(x)
    assert all(
        not e.key.startswith("mi_scope::") for e in profiler_no_hooks.prof.key_averages()
    )

    # 3. 默认 should_install_scope_hooks=True：保留既有模块归因能力，同时
    #    get_launch_profile 仍自动排除 mi_scope::*
    with profile_scope(model, device=cpu) as profiler_with_hooks, torch.inference_mode():
        model.model.embed_tokens(x)
    breakdown = profiler_with_hooks.get_latency_breakdown(top=5)
    assert breakdown is not None
    assert "embedding" in breakdown.time_share_by_module
    launch_with_hooks = profiler_with_hooks.get_launch_profile(top_cpu=10)
    assert launch_with_hooks is not None
    assert all(
        not e.name.startswith("mi_scope::") for e in launch_with_hooks.top_cpu_events
    )


def test_null_profiler_and_create_profiler_factory():
    """未配置 ProfilerConfig 时返回无状态单例 NULL_PROFILER，全部操作为安全 no-op。"""
    profiler = create_profiler(None)
    assert profiler is NULL_PROFILER
    assert isinstance(profiler, NullProfiler)
    assert isinstance(profiler, BaseProfiler)
    assert not profiler.is_active

    with profiler:
        assert not profiler.is_active
        profiler.step()
        assert not profiler.is_active
    profiler.stop()
    assert profiler.get_latency_breakdown() is None
    assert profiler.get_launch_profile() is None


def test_torch_profiler_step_window_state_machine():
    """验证 TorchProfiler 三态显式状态机（IDLE -> WAITING -> ACTIVE -> IDLE）与幂等
    保护。"""
    model = build_tiny_model()
    x = torch.tensor([[1, 2, 3]])
    profiler = create_profiler(
        ProfilerConfig(delay_steps=2, max_steps=2),
        device=torch.device("cpu"),
        model=model,
    )
    assert isinstance(profiler, TorchProfiler)
    # 1. IDLE 态：未调用 start() 时 step() 为 no-op，不隐式启动
    assert not profiler.is_active
    for _ in range(3):
        profiler.step()
    assert not profiler.is_active
    assert profiler.get_latency_breakdown() is None

    # 2. with profiler 显式武装：进入 WAITING（is_active=False）
    active_by_step: list[bool] = []
    with profiler:
        assert not profiler.is_active
        profiler.start()  # 幂等保护：不重置已武装状态
        for _ in range(6):
            active_by_step.append(profiler.is_active)
            with torch.inference_mode():
                model.model.embed_tokens(x)
            profiler.step()
    profiler.stop()  # 幂等保护

    # 步 0、1 WAITING；步 2、3 ACTIVE；步 4、5 自动回到 IDLE
    assert active_by_step == [False, False, True, True, False, False]
    assert not profiler.is_active

    breakdown = profiler.get_latency_breakdown(top=5)
    assert breakdown is not None
    assert breakdown.total_ms > 0
    assert "embedding" in breakdown.time_share_by_module
    launch = profiler.get_launch_profile(top_cpu=5)
    assert launch is not None
    assert len(launch.top_cpu_events) > 0

    # 3. 提前在 WAITING 态退出 with：安全归位 IDLE，不误启动后端
    waiting_only = TorchProfiler(
        ProfilerConfig(delay_steps=3, max_steps=2),
        device=torch.device("cpu"),
        model=model,
    )
    with waiting_only:
        assert not waiting_only.is_active
        waiting_only.step()
    assert not waiting_only.is_active
    assert waiting_only.get_latency_breakdown() is None


def test_torch_profiler_cleans_up_hooks_on_exception():
    """with 块内抛出异常时，TorchProfiler 仍须卸除全部 scope hooks 并恢复非活跃状态。"""
    model = build_tiny_model()
    embed = model.model.embed_tokens
    profiler = TorchProfiler(ProfilerConfig(), device=torch.device("cpu"), model=model)

    was_active_inside = False
    hooks_inside = 0

    def _enter_and_fail() -> None:
        nonlocal was_active_inside, hooks_inside
        with profiler:
            was_active_inside = profiler.is_active
            hooks_inside = len(embed._forward_pre_hooks)
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _enter_and_fail()

    assert was_active_inside
    assert hooks_inside == 1

    assert not profiler.is_active
    assert len(embed._forward_pre_hooks) == 0
    assert len(embed._forward_hooks) == 0


def test_install_scope_hooks_supports_custom_scope_mapping():
    """支持通过 scope_by_class_name / scope_by_module_name 自定义归因映射。"""
    model = build_tiny_model()
    handles = install_scope_hooks(
        model,
        scope_by_class_name={},
        scope_by_module_name={"model.embed_tokens": "custom_embed"},
    )
    try:
        assert len(handles) == 2
        with (
            profile_scope(device=torch.device("cpu")) as profiler,
            torch.inference_mode(),
        ):
            model.model.embed_tokens(torch.tensor([[1, 2]]))
        breakdown = profiler.get_latency_breakdown()
        assert breakdown is not None
        assert "custom_embed" in breakdown.time_share_by_module
    finally:
        for handle in handles:
            handle.remove()


def test_memory_snapshot_tracker_explicit_device_and_engine_close(
    monkeypatch, tiny_model_config
):
    """验证 MemorySnapshotTracker 透传显式 device，以及 EngineCore 上下文退出确定性停止快
    照追踪。"""
    seen_devices: list[torch.device] = []
    target_device = torch.device("cuda:1")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d=None: seen_devices.append(d))
    monkeypatch.setattr(
        torch.cuda,
        "memory_allocated",
        lambda d=None: seen_devices.append(d) or 64 * 1024**2,
    )
    monkeypatch.setattr(
        torch.cuda,
        "max_memory_allocated",
        lambda d=None: seen_devices.append(d) or 128 * 1024**2,
    )

    tracker = MemorySnapshotTracker(enabled=True, device=target_device)
    assert tracker.enabled
    alloc_mb, peak_mb = tracker.record_stage("explicit_device_stage", dump=False)
    assert alloc_mb == 64.0
    assert peak_mb == 128.0
    assert seen_devices == [target_device, target_device, target_device]

    # CPU 设备即使传入 enabled=True 也不会激活 CUDA 快照
    cpu_tracker = MemorySnapshotTracker(enabled=True, device=torch.device("cpu"))
    assert not cpu_tracker.enabled

    # EngineCore 上下文退出确定性调用 snapshot_tracker.stop()
    stop_calls: list[bool] = []
    monkeypatch.setattr(
        MemorySnapshotTracker, "stop", lambda self, *a, **kw: stop_calls.append(True)
    )
    with EngineCore(
        engine_config=EngineConfig(
            kv_cache_config=PagedCacheConfig(block_size=4, num_blocks=8),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=2, batching_policy=RaggedBatchConfig(token_budget=16)
            ),
        ),
        model_config=tiny_model_config,
        device="cpu",
        layout=EngineLayout(
            num_blocks=8,
            max_blocks_per_req=4,
            max_running_requests=2,
        ),
    ) as engine:
        assert engine.snapshot_tracker.device == torch.device("cpu")
        assert engine.worker.profiler is NULL_PROFILER
        assert stop_calls == []
    assert stop_calls == [True]


def test_engine_core_runtime_steps_record_snapshot_without_per_step_dump(
    monkeypatch, tiny_model_config
):
    """验证 EngineCore 仅初始化节点独立 dump，运行主循环（Prefill/MIXED/Decode）均
    dump=False 并汇总至 snapshot_full.pickle。"""
    recorded: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        MemorySnapshotTracker,
        "record_stage",
        lambda self, stage_name, dump=True, sampling_rate=None: (
            recorded.append((stage_name, dump)) or (0.0, 0.0)
        ),
    )

    # token_budget=6 + 两请求 [1..4] & [5..8]：首步 Prefill(4) + 2 tokens chunk，次步
    # MIXED（含 Decode + 剩余 chunk），随后纯 Decode。
    requests = make_requests([[1, 2, 3, 4], [5, 6, 7, 8]], [3, 2])
    with EngineCore(
        engine_config=EngineConfig(
            kv_cache_config=PagedCacheConfig(block_size=4, num_blocks=16),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=2, batching_policy=RaggedBatchConfig(token_budget=6)
            ),
        ),
        model_config=tiny_model_config,
        device="cpu",
        layout=EngineLayout(
            num_blocks=16,
            max_blocks_per_req=4,
            max_running_requests=2,
        ),
    ) as engine:
        engine.run(requests, stop_on_eos=False)

    assert recorded[:2] == [
        ("00_paged_before_pool_init", True),
        ("01_paged_pool_allocated", True),
    ]
    runtime_records = recorded[2:]
    runtime_stages = {stage for stage, _ in runtime_records}
    assert {
        "02_paged_prefill_step",
        "02_paged_mixed_step",
        "03_paged_decode_step",
    } <= runtime_stages
    assert all(dump is False for _, dump in runtime_records)


def test_engine_core_step_window_profiling_skips_prefill_and_populates_breakdown(
    tiny_model_config,
):
    """验证 EngineCore 按 delay_steps / max_steps 窗口剖析主循环，并在结束后自动停止与回填
    op_breakdown。"""
    requests = make_requests([[1, 2, 3, 4], [5, 6, 7]], [4, 4])

    # 1. 未配置 profiler_config：注入 NULL_PROFILER，op_breakdown 为 None
    with EngineCore(
        engine_config=EngineConfig(
            kv_cache_config=PagedCacheConfig(block_size=4, num_blocks=16),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=2, batching_policy=RaggedBatchConfig(token_budget=16)
            ),
        ),
        model_config=tiny_model_config,
        device="cpu",
        layout=EngineLayout(
            num_blocks=16,
            max_blocks_per_req=4,
            max_running_requests=2,
        ),
    ) as baseline_engine:
        assert baseline_engine.worker.profiler is NULL_PROFILER
        baseline = baseline_engine.run(requests, stop_on_eos=False)
    assert baseline.op_breakdown is None

    # 2. delay_steps=1, max_steps=2：跳过步 0（Prefill），仅采集步 1、2（Decode），步 3 自
    #    动停止
    active_trace: list[bool] = []
    with EngineCore(
        engine_config=EngineConfig(
            kv_cache_config=PagedCacheConfig(block_size=4, num_blocks=16),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=2, batching_policy=RaggedBatchConfig(token_budget=16)
            ),
        ),
        model_config=tiny_model_config,
        device="cpu",
        layout=EngineLayout(
            num_blocks=16,
            max_blocks_per_req=4,
            max_running_requests=2,
        ),
        profiler_config=ProfilerConfig(delay_steps=1, max_steps=2, report_top_kernels=5),
    ) as profiled_engine:
        orig_execute = profiled_engine._execute_step

        def _spy_execute(*args, **kwargs):
            active_trace.append(profiled_engine.worker.profiler.is_active)
            return orig_execute(*args, **kwargs)

        profiled_engine._execute_step = _spy_execute  # type: ignore[method-assign]
        profiled = profiled_engine.run(requests, stop_on_eos=False)
        assert not profiled_engine.worker.profiler.is_active
        launch_profile = profiled_engine.worker.profiler.get_launch_profile(top_cpu=5)

    # 共 4 步（1 Prefill + 3 Decode）：仅步 1、2 处于活跃采集窗口
    assert active_trace == [False, True, True, False]
    assert [s.token_ids for s in profiled.sequences] == [
        s.token_ids for s in baseline.sequences
    ]
    assert profiled.op_breakdown is not None
    assert profiled.op_breakdown.total_ms > 0
    assert len(profiled.op_breakdown.top_kernels) <= 5
    assert "attention_block" in profiled.op_breakdown.time_share_by_module
    assert "mlp_block" in profiled.op_breakdown.time_share_by_module
    assert launch_profile is not None
    assert len(launch_profile.top_cpu_events) > 0


@pytest.mark.parametrize(
    "kv_cache_config",
    [PagedCacheConfig(block_size=4), DenseCacheConfig()],
    ids=["paged", "dense"],
)
def test_generate_continuous_batching_with_profile_and_trace(
    kv_cache_config, tmp_path, tiny_model_config
):
    """验证 generate() 在 Paged / Dense continuous-batching 路径均支持 profiler_config 与
    Trace 落盘。"""
    config = EngineConfig(
        kv_cache_config,
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
    )
    prompts = [[1, 2, 3, 4], [5, 6, 7]]

    ref = generate(
        config,
        tiny_model_config,
        "cpu",
        prompts,
        max_new_tokens=3,
        options=GenerationOptions(stop_on_eos=False),
    )
    assert ref.op_breakdown is None

    trace_dir = tmp_path / f"trace_{kv_cache_config.kind}"
    prof_cfg = ProfilerConfig.for_trace(trace_dir, report_top_kernels=4)
    res = generate(
        config,
        tiny_model_config,
        "cpu",
        prompts,
        max_new_tokens=3,
        options=GenerationOptions(
            stop_on_eos=False,
            profiler_config=prof_cfg,
        ),
    )
    assert [s.token_ids for s in res.sequences] == [s.token_ids for s in ref.sequences]
    assert res.op_breakdown is not None
    assert res.op_breakdown.total_ms > 0
    assert len(res.op_breakdown.top_kernels) <= 4
    assert "attention_block" in res.op_breakdown.time_share_by_module
    trace_files = list(trace_dir.glob("*.pt.trace.json"))
    assert len(trace_files) >= 1
    assert trace_files[0].stat().st_size > 0


def test_profiler_config_for_cuda_and_backend_validation():
    """验证 ProfilerConfig.for_cuda 默认值、自定义参数及非法 backend 校验。"""
    default_cuda = ProfilerConfig.for_cuda()
    assert default_cuda.backend == "cuda"
    assert default_cuda.delay_steps == 0
    assert default_cuda.max_steps is None
    assert default_cuda.should_toggle_cuda_profiler is True

    nvtx_only = ProfilerConfig.for_cuda(
        delay_steps=2, max_steps=4, should_toggle_cuda_profiler=False
    )
    assert nvtx_only.backend == "cuda"
    assert nvtx_only.delay_steps == 2
    assert nvtx_only.max_steps == 4
    assert nvtx_only.should_toggle_cuda_profiler is False

    with pytest.raises(ValueError, match="未知 profiler backend"):
        ProfilerConfig(backend="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="TorchProfiler 仅支持 backend='torch'"):
        TorchProfiler(default_cuda)

    with (
        pytest.raises(ValueError, match="TorchProfiler 仅支持 backend='torch'"),
        profile_scope(config=default_cuda),
    ):
        pass

    with pytest.raises(ValueError, match="CudaProfiler 仅支持 backend='cuda'"):
        CudaProfiler(ProfilerConfig())


def test_cuda_profiler_lifecycle_nvtx_and_cleanup(monkeypatch):
    """验证 CudaProfiler 三态窗口、cudaProfilerStart/Stop、NVTX push/pop 与异常清理。"""
    events: list[tuple[str, object]] = []
    target_device = torch.device("cuda:0")

    class _FakeCudart:
        def cudaProfilerStart(self) -> None:
            events.append(("profiler_start", None))

        def cudaProfilerStop(self) -> None:
            events.append(("profiler_stop", None))

    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda d=None: events.append(("sync", d))
    )
    monkeypatch.setattr(torch.cuda, "cudart", lambda: _FakeCudart())
    monkeypatch.setattr(
        torch.cuda.nvtx, "range_push", lambda name: events.append(("nvtx_push", name))
    )
    monkeypatch.setattr(
        torch.cuda.nvtx, "range_pop", lambda: events.append(("nvtx_pop", None))
    )

    # 1. delay_steps=1, max_steps=2：步 0 WAITING 不打点；步 1、2 ACTIVE 启停并打 NVTX；
    #    步 3 IDLE 不打点
    profiler = create_profiler(
        ProfilerConfig.for_cuda(delay_steps=1, max_steps=2),
        device=target_device,
    )
    assert isinstance(profiler, CudaProfiler)
    with profiler:
        for step_idx in range(4):
            with profiler.range(f"phase:step_{step_idx}"):
                pass
            profiler.step()

    assert events == [
        ("sync", target_device),
        ("profiler_start", None),
        ("nvtx_push", "phase:step_1"),
        ("nvtx_pop", None),
        ("nvtx_push", "phase:step_2"),
        ("nvtx_pop", None),
        ("sync", target_device),
        ("profiler_stop", None),
    ]
    assert profiler.get_latency_breakdown() is None
    assert profiler.get_launch_profile() is None

    # 2. should_toggle_cuda_profiler=False：仅发射 NVTX，不触发 cudaProfilerStart/Stop
    events.clear()
    nvtx_profiler = create_profiler(
        ProfilerConfig.for_cuda(should_toggle_cuda_profiler=False),
        device=target_device,
    )
    with nvtx_profiler, nvtx_profiler.range("phase:mixed"):
        pass
    assert events == [("nvtx_push", "phase:mixed"), ("nvtx_pop", None)]

    # 3. 异常路径：NVTX range_pop 与 cudaProfilerStop 均须配对释放
    events.clear()
    err_profiler = create_profiler(ProfilerConfig.for_cuda(), device=target_device)
    with (
        pytest.raises(RuntimeError, match="boom"),
        err_profiler,
        err_profiler.range("phase:decode"),
    ):
        raise RuntimeError("boom")
    assert events == [
        ("sync", target_device),
        ("profiler_start", None),
        ("nvtx_push", "phase:decode"),
        ("nvtx_pop", None),
        ("sync", target_device),
        ("profiler_stop", None),
    ]
    assert not err_profiler.is_active

    # 4. CPU 设备：全部 CUDA/NVTX 调用为安全 no-op
    events.clear()
    cpu_profiler = create_profiler(ProfilerConfig.for_cuda(), device=torch.device("cpu"))
    with cpu_profiler, cpu_profiler.range("phase:prefill"):
        pass
    assert events == []


def test_mini_infra_nvtx_env_toggle(monkeypatch):
    """验证 MINI_INFRA_NVTX 环境变量零侵入开关，且显式 ProfilerConfig 优先级高于环境
    变量。"""
    monkeypatch.delenv("MINI_INFRA_NVTX", raising=False)
    assert create_profiler(None, device=torch.device("cpu")) is NULL_PROFILER

    monkeypatch.setenv("MINI_INFRA_NVTX", "0")
    assert create_profiler(None, device=torch.device("cpu")) is NULL_PROFILER

    monkeypatch.setenv("MINI_INFRA_NVTX", "1")
    env_profiler = create_profiler(None, device=torch.device("cuda:0"))
    assert isinstance(env_profiler, CudaProfiler)
    assert env_profiler.config.backend == "cuda"
    assert env_profiler.config.should_toggle_cuda_profiler is False

    # 显式传入 TorchProfiler 配置时不受 MINI_INFRA_NVTX 劫持
    explicit_torch = create_profiler(ProfilerConfig(), device=torch.device("cpu"))
    assert isinstance(explicit_torch, TorchProfiler)


def test_engine_core_emits_step_level_phase_ranges(monkeypatch, tiny_model_config):
    """验证 EngineCore 在 ragged-batch 混批中按步准确发射 phase:prefill / phase:mixed /
    phase:decode 标签。"""
    # 请求 0 为 4-token（t=0），请求 1 为 8-token（t=0，超出 token_budget=6 拆为多块，
    # 与请求 0 的 Decode 混批触发 phase:mixed）
    requests = [
        Request(request_idx=0, token_ids=(1, 2, 3, 4), max_new_tokens=3, arrival_ms=0.0),
        Request(
            request_idx=1,
            token_ids=(5, 6, 7, 8, 9, 10, 11, 12),
            max_new_tokens=2,
            arrival_ms=0.0,
        ),
    ]

    recorded_ranges: list[str] = []
    orig_range = CudaProfiler.range

    def _spy_range(self: CudaProfiler, name: str):
        if self.is_active:
            recorded_ranges.append(name)
        return orig_range(self, name)

    monkeypatch.setattr(CudaProfiler, "range", _spy_range)

    # 通过 MINI_INFRA_NVTX=1 零侵入激活（不传 profiler_config）
    monkeypatch.setenv("MINI_INFRA_NVTX", "1")
    with EngineCore(
        engine_config=EngineConfig(
            kv_cache_config=PagedCacheConfig(block_size=4, num_blocks=16),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=2, batching_policy=RaggedBatchConfig(token_budget=6)
            ),
        ),
        model_config=tiny_model_config,
        device="cpu",
        layout=EngineLayout(
            num_blocks=16,
            max_blocks_per_req=4,
            max_running_requests=2,
        ),
    ) as engine:
        assert isinstance(engine.worker.profiler, CudaProfiler)
        assert engine.worker.profiler.config.should_toggle_cuda_profiler is False
        res = engine.run(requests, stop_on_eos=False)

    assert "phase:prefill" in recorded_ranges
    assert "phase:mixed" in recorded_ranges
    assert "phase:decode" in recorded_ranges
    sm = res.schedule_metrics
    assert recorded_ranges.count("phase:prefill") == sm.num_prefill_steps
    assert recorded_ranges.count("phase:mixed") == sm.num_mixed_steps
    assert recorded_ranges.count("phase:decode") == sm.num_decode_steps
