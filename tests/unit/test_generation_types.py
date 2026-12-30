"""方案 B 零妥协强类型架构单元测试。

验证：
1. 全面属性化（Dot-attribute Access）与不可变数据类（frozen dataclass）
2. 彻底消除方括号字典访问与 __getattr__ 穿透
3. 对称结果与指标分层（GenerationResult / LockstepResult / ScheduleResult,
   ExecutionMetrics / LockstepMetrics）
4. 计算逻辑与容器分离纯函数（build_memory_profile, compute_execution_metrics,
   compute_lockstep_metrics 等）
"""

from dataclasses import FrozenInstanceError, is_dataclass

import pytest
import torch

from mini_infra.core.types import SequenceOutput
from mini_infra.engine.legacy import (
    LockstepMetrics,
    LockstepResult,
    SerialMergeOptions,
    compute_lockstep_metrics,
    merge_serial_generation_results,
)
from mini_infra.engine.metrics import (
    BatchScheduleInfo,
    ExecutionMetrics,
    GenerationTrace,
    KVCacheProfile,
    MemoryProfile,
    PagedCacheProfile,
    build_memory_profile,
    compute_execution_metrics,
    summarize_repeated_kv_cache_profiles,
    summarize_repeated_paged_cache_profiles,
)
from mini_infra.engine.results import GenerationResult
from mini_infra.entrypoints.types import GenerationOptions
from mini_infra.profiling import KernelInfo, OpLatencyBreakdown
from mini_infra.utils import percentile


def test_frozen_dataclass_contract():
    """验证所有核心数据类均为 frozen dataclass，且支持不可变性保护。"""
    classes = [
        SequenceOutput,
        GenerationOptions,
        MemoryProfile,
        ExecutionMetrics,
        LockstepMetrics,
        GenerationTrace,
        BatchScheduleInfo,
        GenerationResult,
        LockstepResult,
        SerialMergeOptions,
        KernelInfo,
        OpLatencyBreakdown,
    ]
    for cls in classes:
        assert is_dataclass(cls), f"{cls.__name__} 应当是 dataclass"

    seq = SequenceOutput(
        request_idx=0,
        token_ids=[1, 2, 3],
        prompt_len=4,
        output_len=3,
        finish_reason="stop",
    )
    with pytest.raises(FrozenInstanceError):
        seq.finish_reason = "max_tokens"  # type: ignore[misc]

    mem = MemoryProfile(
        baseline_mb=100.0,
        prefill_mb=150.0,
        peak_allocated_mb=200.0,
        peak_reserved_mb=250.0,
        kv_cache=KVCacheProfile(peak_live_kv_cache_mb=30.0),
    )
    with pytest.raises(FrozenInstanceError):
        mem.baseline_mb = 120.0  # type: ignore[misc]


def test_no_subscript_or_dynamic_attr_proxy():
    """验证彻底移除了字典访问与 __getattr__ 代理。"""
    seq = SequenceOutput(
        request_idx=0,
        token_ids=[10, 20],
        prompt_len=2,
        output_len=2,
        finish_reason="max_tokens",
    )
    metrics = ExecutionMetrics(
        e2e_wall_ms=20.0,
        e2e_model_ms=20.0,
        throughput_tok_s=100.0,
        throughput_req_s=50.0,
        effective_prompt_tok_s=200.0,
        padded_prompt_tok_s=200.0,
        total_throughput_tok_s=200.0,
        gpu_time_ratio=1.0,
    )
    lockstep_metrics = LockstepMetrics(
        ttft_ms=10.0,
        mean_tpot_ms=5.0,
        p50_tpot_ms=5.0,
        p95_tpot_ms=5.0,
    )
    mem = MemoryProfile(
        baseline_mb=100.0,
        prefill_mb=120.0,
        peak_allocated_mb=150.0,
        peak_reserved_mb=200.0,
        kv_cache=KVCacheProfile(peak_live_kv_cache_mb=10.0),
    )
    trace = GenerationTrace(
        step_latencies_ms=[10.0, 5.0, 5.0],
        num_active_tokens_per_step=[1, 1, 1],
    )
    result = LockstepResult(
        sequences=[seq],
        metrics=metrics,
        lockstep_metrics=lockstep_metrics,
        memory=mem,
        trace=trace,
        batch_size=1,
    )
    assert isinstance(result, GenerationResult)
    assert torch.equal(result.padded_output_tokens(), torch.tensor([[10, 20]]))

    # 1. 方括号访问引发 TypeError（'LockstepResult' object is not subscriptable）
    with pytest.raises(TypeError):
        _ = result["metrics"]  # type: ignore[index]
    with pytest.raises(TypeError):
        _ = result["ttft_ms"]  # type: ignore[index]
    with pytest.raises(TypeError):
        _ = result["baseline_mb"]  # type: ignore[index]

    # 2. 彻底无 get / __contains__ / __getattr__ 代理
    assert not hasattr(result, "get")
    with pytest.raises(AttributeError):
        _ = result.ttft_ms  # 不再穿透代理，必须 result.lockstep_metrics.ttft_ms
    with pytest.raises(AttributeError):
        _ = result.metrics.ttft_ms  # ExecutionMetrics 不含齐步专属延迟字段
    with pytest.raises(AttributeError):
        _ = result.baseline_mb  # 必须 result.memory.baseline_mb
    with pytest.raises(TypeError):
        _ = "metrics" in result  # type: ignore[operator]

    # 3. 强类型点属性访问
    assert result.lockstep_metrics.ttft_ms == 10.0
    assert result.metrics.throughput_tok_s == 100.0
    assert result.memory.peak_allocated_mb == 150.0
    assert result.trace.step_latencies_ms == [10.0, 5.0, 5.0]
    assert result.sequences[0].token_ids == [10, 20]


def test_memory_profile_properties():
    """验证 MemoryProfile 的只读动态属性计算。"""
    mem = MemoryProfile(
        baseline_mb=100.0,
        prefill_mb=140.0,
        peak_allocated_mb=180.0,
        peak_reserved_mb=220.0,
        kv_cache=KVCacheProfile(peak_live_kv_cache_mb=25.0),
    )
    assert mem.dynamic_peak_mb == pytest.approx(80.0)  # 180 - 100
    assert mem.fragmentation_mb == pytest.approx(40.0)  # 220 - 180

    # 验证非负防护
    mem_low = MemoryProfile(
        baseline_mb=200.0,
        prefill_mb=150.0,
        peak_allocated_mb=150.0,
        peak_reserved_mb=100.0,
        kv_cache=KVCacheProfile(peak_live_kv_cache_mb=10.0),
    )
    assert mem_low.dynamic_peak_mb == 0.0
    assert mem_low.fragmentation_mb == 0.0


def test_build_memory_profile():
    """验证 build_memory_profile 字节到 MB 转换。"""
    mib = 1024**2
    mem = build_memory_profile(
        baseline_allocated_bytes=100 * mib,
        memory_after_prefill_bytes=150 * mib,
        peak_allocated_bytes=200 * mib,
        peak_reserved_bytes=300 * mib,
        cache_bytes=50 * mib,
    )
    assert mem.baseline_mb == 100.0
    assert mem.prefill_mb == 150.0
    assert mem.peak_allocated_mb == 200.0
    assert mem.peak_reserved_mb == 300.0
    assert mem.kv_cache.peak_live_kv_cache_mb == 50.0
    assert mem.dynamic_peak_mb == 100.0
    assert mem.fragmentation_mb == 100.0


def test_summarize_repeated_cache_profiles():
    """验证多轮同构 KV Cache 与 Paged Cache 画像的汇总与断言。"""
    assert summarize_repeated_paged_cache_profiles([]) is None

    p1 = PagedCacheProfile(
        block_size=16,
        bytes_per_block=4096,
        num_blocks=100,
        peak_used_blocks=20,
        block_cold_allocation_count=20,
        block_reuse_count=5,
        block_release_count=10,
        mean_block_utilization=0.75,
    )
    p2 = PagedCacheProfile(
        block_size=16,
        bytes_per_block=4096,
        num_blocks=100,
        peak_used_blocks=25,
        block_cold_allocation_count=22,
        block_reuse_count=8,
        block_release_count=12,
        mean_block_utilization=0.85,
    )

    merged_paged = summarize_repeated_paged_cache_profiles([p1, p2])
    assert merged_paged is not None
    assert merged_paged.block_size == 16
    assert merged_paged.bytes_per_block == 4096
    assert merged_paged.num_blocks == 100
    assert merged_paged.peak_used_blocks == 25
    assert merged_paged.block_cold_allocation_count == 42
    assert merged_paged.block_reuse_count == 13
    assert merged_paged.block_release_count == 22
    assert merged_paged.mean_block_utilization == pytest.approx(0.80)
    assert merged_paged.to_dict()["mean_block_utilization"] == pytest.approx(0.80)

    # 异构配置断言失败
    p_diff_block_size = PagedCacheProfile(
        block_size=32, bytes_per_block=4096, num_blocks=100
    )
    with pytest.raises(AssertionError, match="identical physical pool configuration"):
        summarize_repeated_paged_cache_profiles([p1, p_diff_block_size])

    p_diff_num_blocks = PagedCacheProfile(
        block_size=16, bytes_per_block=4096, num_blocks=128
    )
    with pytest.raises(AssertionError, match="identical physical pool configuration"):
        summarize_repeated_paged_cache_profiles([p1, p_diff_num_blocks])

    # KVCacheProfile 聚合
    kv1 = KVCacheProfile(
        peak_live_kv_cache_mb=10.0,
        peak_kv_cache_pool_mb=50.0,
        cache_realign_moved_bytes=100,
        accessed_kv_cache_tokens=500,
        paged_cache=p1,
    )
    kv2 = KVCacheProfile(
        peak_live_kv_cache_mb=12.0,
        peak_kv_cache_pool_mb=50.0,
        cache_realign_moved_bytes=200,
        accessed_kv_cache_tokens=600,
        paged_cache=p2,
    )
    merged_kv = summarize_repeated_kv_cache_profiles([kv1, kv2])
    assert merged_kv.peak_live_kv_cache_mb == 12.0
    assert merged_kv.peak_kv_cache_pool_mb == 50.0
    assert merged_kv.cache_realign_moved_bytes == 300
    assert merged_kv.accessed_kv_cache_tokens == 1100
    assert merged_kv.paged_cache == merged_paged


def test_compute_lockstep_and_execution_metrics():
    """验证 compute_lockstep_metrics 与 compute_execution_metrics 纯函数。"""
    step_latencies = [10.0, 2.0, 4.0, 6.0, 8.0]
    lockstep_metrics = compute_lockstep_metrics(step_latencies)
    exec_metrics = compute_execution_metrics(
        e2e_wall_ms=35.0,
        e2e_model_ms=30.0,
        num_output_tokens=8,
        num_requests=2,
        num_prompt_tokens=16,
        num_padded_prompt_tokens=16,
        prefill_ms=10.0,
        is_cuda=True,
    )
    assert isinstance(lockstep_metrics, LockstepMetrics)
    assert isinstance(exec_metrics, ExecutionMetrics)
    assert lockstep_metrics.ttft_ms == 10.0
    assert lockstep_metrics.mean_tpot_ms == (2.0 + 4.0 + 6.0 + 8.0) / 4  # 5.0
    assert lockstep_metrics.p50_tpot_ms == percentile([2.0, 4.0, 6.0, 8.0], 50)
    assert lockstep_metrics.p95_tpot_ms == percentile([2.0, 4.0, 6.0, 8.0], 95)
    assert exec_metrics.e2e_wall_ms == 35.0
    assert exec_metrics.e2e_model_ms == 30.0
    assert exec_metrics.throughput_tok_s == pytest.approx(8 / (30.0 / 1000))
    assert exec_metrics.total_throughput_tok_s == pytest.approx((16 + 8) / (30.0 / 1000))
    assert exec_metrics.throughput_req_s == pytest.approx(2 * 1000 / 30.0)
    assert exec_metrics.gpu_time_ratio == pytest.approx(30.0 / 35.0)


def test_merge_serial_generation_results():
    """验证串行多请求 LockstepResult 合并逻辑。"""
    res1 = LockstepResult(
        sequences=[
            SequenceOutput(
                request_idx=0,
                token_ids=[1, 2],
                prompt_len=3,
                output_len=2,
                finish_reason="stop",
            )
        ],
        metrics=ExecutionMetrics(
            e2e_wall_ms=20.0,
            e2e_model_ms=18.0,
            throughput_tok_s=100.0,
            throughput_req_s=50.0,
            effective_prompt_tok_s=300.0,
            padded_prompt_tok_s=300.0,
            total_throughput_tok_s=250.0,
            gpu_time_ratio=0.9,
        ),
        lockstep_metrics=LockstepMetrics(
            ttft_ms=10.0,
            mean_tpot_ms=5.0,
            p50_tpot_ms=5.0,
            p95_tpot_ms=5.0,
        ),
        memory=MemoryProfile(
            baseline_mb=100.0,
            prefill_mb=120.0,
            peak_allocated_mb=150.0,
            peak_reserved_mb=200.0,
            kv_cache=KVCacheProfile(peak_live_kv_cache_mb=10.0),
        ),
        trace=GenerationTrace(
            step_latencies_ms=[10.0, 4.0, 4.0],
            num_active_tokens_per_step=[1, 1, 1],
        ),
        batch_size=1,
    )

    res2 = LockstepResult(
        sequences=[
            SequenceOutput(
                request_idx=0,
                token_ids=[3, 4, 5],
                prompt_len=4,
                output_len=3,
                finish_reason="max_tokens",
            )
        ],
        metrics=ExecutionMetrics(
            e2e_wall_ms=30.0,
            e2e_model_ms=28.0,
            throughput_tok_s=100.0,
            throughput_req_s=33.3,
            effective_prompt_tok_s=400.0,
            padded_prompt_tok_s=400.0,
            total_throughput_tok_s=250.0,
            gpu_time_ratio=0.93,
        ),
        lockstep_metrics=LockstepMetrics(
            ttft_ms=12.0,
            mean_tpot_ms=6.0,
            p50_tpot_ms=6.0,
            p95_tpot_ms=6.0,
        ),
        memory=MemoryProfile(
            baseline_mb=100.0,
            prefill_mb=130.0,
            peak_allocated_mb=180.0,
            peak_reserved_mb=220.0,
            kv_cache=KVCacheProfile(peak_live_kv_cache_mb=15.0),
        ),
        trace=GenerationTrace(
            step_latencies_ms=[12.0, 6.0, 6.0, 4.0],
            num_active_tokens_per_step=[1, 1, 1, 1],
        ),
        batch_size=1,
    )

    merged = merge_serial_generation_results([res1, res2])
    assert isinstance(merged, LockstepResult)

    # 1. 验证 Sequences 与 Padded Tokens
    assert merged.batch_size == 2
    assert len(merged.sequences) == 2
    assert merged.sequences[0].request_idx == 0
    assert merged.sequences[0].token_ids == [1, 2]
    assert merged.sequences[1].request_idx == 1
    assert merged.sequences[1].token_ids == [3, 4, 5]
    assert merged.padded_output_tokens().shape == (2, 3)
    assert merged.padded_output_tokens().tolist() == [[1, 2, 0], [3, 4, 5]]

    # 2. 验证 Memory
    assert merged.memory.baseline_mb == 100.0
    assert merged.memory.prefill_mb == 130.0
    assert merged.memory.peak_allocated_mb == 180.0
    assert merged.memory.peak_reserved_mb == 220.0
    assert merged.memory.kv_cache.peak_live_kv_cache_mb == 15.0

    # 3. 验证 Metrics 与 LockstepMetrics（默认 mean 聚合）
    assert merged.metrics.e2e_wall_ms == 25.0  # (20 + 30) / 2
    assert merged.metrics.e2e_model_ms == 23.0  # (18 + 28) / 2
    assert merged.lockstep_metrics.ttft_ms == 11.0  # (10 + 12) / 2
    assert merged.lockstep_metrics.mean_tpot_ms == 5.5  # (5 + 6) / 2
    assert merged.lockstep_metrics.p50_tpot_ms == 5.5  # (5 + 6) / 2
    assert merged.lockstep_metrics.p95_tpot_ms == 5.5  # (5 + 6) / 2
    assert merged.metrics.throughput_req_s == pytest.approx((50.0 + 33.3) / 2)
    assert merged.metrics.throughput_tok_s == pytest.approx(100.0)
    assert merged.metrics.gpu_time_ratio == pytest.approx(46.0 / 50.0)

    # 4. 验证 Trace
    assert len(merged.trace.step_latencies_ms) == 7
    assert merged.trace.num_active_tokens_per_step == [1, 1, 1, 1, 1, 1, 1]


def test_merge_serial_generation_results_with_options():
    """验证 merge_serial_generation_results 空序列校验及三域 SerialMergeOptions 合并正确
    性。"""
    with pytest.raises(ValueError, match="results 不能为空"):
        merge_serial_generation_results([])

    res1 = LockstepResult(
        sequences=[
            SequenceOutput(
                request_idx=0,
                token_ids=[1, 2],
                prompt_len=2,
                output_len=2,
                finish_reason="stop",
            )
        ],
        metrics=ExecutionMetrics(
            e2e_wall_ms=20.0,
            e2e_model_ms=18.0,
            throughput_tok_s=100.0,
            throughput_req_s=50.0,
            effective_prompt_tok_s=300.0,
            padded_prompt_tok_s=300.0,
            total_throughput_tok_s=250.0,
            gpu_time_ratio=0.9,
        ),
        lockstep_metrics=LockstepMetrics(
            ttft_ms=10.0,
            mean_tpot_ms=4.0,
            p50_tpot_ms=4.0,
            p95_tpot_ms=4.0,
        ),
        memory=MemoryProfile(
            baseline_mb=100.0,
            prefill_mb=120.0,
            peak_allocated_mb=150.0,
            peak_reserved_mb=200.0,
            kv_cache=KVCacheProfile(peak_live_kv_cache_mb=10.0),
        ),
        trace=GenerationTrace(
            step_latencies_ms=[10.0, 4.0], num_active_tokens_per_step=[1, 1]
        ),
        batch_size=1,
    )
    res2 = LockstepResult(
        sequences=[
            SequenceOutput(
                request_idx=0,
                token_ids=[3, 4],
                prompt_len=2,
                output_len=2,
                finish_reason="stop",
            )
        ],
        metrics=ExecutionMetrics(
            e2e_wall_ms=40.0,
            e2e_model_ms=36.0,
            throughput_tok_s=50.0,
            throughput_req_s=25.0,
            effective_prompt_tok_s=100.0,
            padded_prompt_tok_s=100.0,
            total_throughput_tok_s=100.0,
            gpu_time_ratio=0.8,
        ),
        lockstep_metrics=LockstepMetrics(
            ttft_ms=20.0,
            mean_tpot_ms=8.0,
            p50_tpot_ms=8.0,
            p95_tpot_ms=8.0,
        ),
        memory=MemoryProfile(
            baseline_mb=120.0,
            prefill_mb=140.0,
            peak_allocated_mb=180.0,
            peak_reserved_mb=250.0,
            kv_cache=KVCacheProfile(peak_live_kv_cache_mb=20.0),
        ),
        trace=GenerationTrace(
            step_latencies_ms=[20.0, 8.0], num_active_tokens_per_step=[1, 1]
        ),
        batch_size=1,
    )

    # 1. 三域独立配置：metrics="sum", lockstep_metrics="max", memory="min"
    opt_domains = SerialMergeOptions(metrics="sum", lockstep_metrics="max", memory="min")
    merged_domains = merge_serial_generation_results([res1, res2], options=opt_domains)
    assert merged_domains.metrics.e2e_wall_ms == 60.0  # sum: 20 + 40
    assert merged_domains.metrics.e2e_model_ms == 54.0  # sum: 18 + 36
    assert merged_domains.lockstep_metrics.ttft_ms == 20.0  # max(10, 20)
    assert merged_domains.lockstep_metrics.mean_tpot_ms == 8.0  # max(4, 8)
    assert merged_domains.lockstep_metrics.p50_tpot_ms == 8.0
    assert merged_domains.metrics.throughput_tok_s == 150.0  # sum: 100 + 50
    assert merged_domains.metrics.effective_prompt_tok_s == 400.0  # sum: 300 + 100
    assert merged_domains.metrics.gpu_time_ratio == pytest.approx(54.0 / 60.0)
    assert merged_domains.memory.baseline_mb == 100.0  # min(100, 120)
    assert merged_domains.memory.peak_allocated_mb == 150.0  # min(150, 180)
    assert merged_domains.memory.kv_cache.peak_live_kv_cache_mb == 10.0  # min(10, 20)

    # 2. 字段级精确覆盖：metrics="sum", lockstep_metrics="max", 但 ttft_ms="min",
    #    peak_allocated_mb="mean"
    opt_field = SerialMergeOptions(
        metrics="sum",
        lockstep_metrics="max",
        ttft_ms="min",
        peak_allocated_mb="mean",
    )
    merged_field = merge_serial_generation_results([res1, res2], options=opt_field)
    assert merged_field.metrics.e2e_wall_ms == 60.0
    assert merged_field.lockstep_metrics.ttft_ms == 10.0  # 字段覆盖 min(10, 20)
    assert merged_field.lockstep_metrics.mean_tpot_ms == 8.0  # 继承域级 max(4, 8)
    assert merged_field.memory.peak_allocated_mb == 165.0  # mean(150, 180)
    assert merged_field.memory.peak_reserved_mb == 250.0  # memory 默认 max(200, 250)

    # 3. 验证 gpu_time_ratio 完全不受 e2e 时间归约函数影响
    opt_diff = SerialMergeOptions(e2e_wall_ms="max", e2e_model_ms="min")
    merged_diff = merge_serial_generation_results([res1, res2], options=opt_diff)
    assert merged_diff.metrics.e2e_wall_ms == 40.0
    assert merged_diff.metrics.e2e_model_ms == 18.0
    assert merged_diff.metrics.gpu_time_ratio == pytest.approx(54.0 / 60.0)

    # 4. 自定义 Callable 归约函数
    opt_custom = SerialMergeOptions(ttft_ms=lambda vals: max(vals) * 2.0)
    merged_custom = merge_serial_generation_results([res1, res2], options=opt_custom)
    assert merged_custom.lockstep_metrics.ttft_ms == 40.0

    # 5. 非法归约函数字符串引发 ValueError
    with pytest.raises(ValueError, match="Unsupported merge function"):
        _ = merge_serial_generation_results(
            [res1, res2], options=SerialMergeOptions(metrics="unknown_fn")
        )  # type: ignore[arg-type]


def test_padded_output_tokens_method():
    """验证 padded_output_tokens 方法在单请求、多请求、默认及自定义 pad_token_id 场景下的
    正确性。"""
    # 1. 变长 sequences
    seqs = [
        SequenceOutput(
            request_idx=0,
            token_ids=[1, 2],
            prompt_len=2,
            output_len=2,
            finish_reason="stop",
        ),
        SequenceOutput(
            request_idx=1,
            token_ids=[3, 4, 5, 6],
            prompt_len=4,
            output_len=4,
            finish_reason="max_tokens",
        ),
        SequenceOutput(
            request_idx=2,
            token_ids=[7],
            prompt_len=1,
            output_len=1,
            finish_reason="stop",
        ),
    ]
    res = GenerationResult(
        sequences=seqs,
        metrics=ExecutionMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        memory=MemoryProfile(0, 0, 0, 0, 0),
        trace=GenerationTrace([], []),
        batch_size=3,
    )
    # 默认整批 2D：pad_token_id=0
    assert res.padded_output_tokens().shape == (3, 4)
    assert res.padded_output_tokens().tolist() == [
        [1, 2, 0, 0],
        [3, 4, 5, 6],
        [7, 0, 0, 0],
    ]

    # 显式传入自定义 pad_token_id=99
    custom_padded = res.padded_output_tokens(pad_token_id=99)
    assert custom_padded.shape == (3, 4)
    assert custom_padded.tolist() == [
        [1, 2, 99, 99],
        [3, 4, 5, 6],
        [7, 99, 99, 99],
    ]

    # 2. 单个 request_idx 输入：返回 1D Tensor
    req0 = res.padded_output_tokens(0)
    assert req0.shape == (2,)
    assert req0.tolist() == [1, 2]

    req1 = res.padded_output_tokens(request_idx=1)
    assert req1.shape == (4,)
    assert req1.tolist() == [3, 4, 5, 6]

    # 不存在的 request_idx 引发 IndexError
    with pytest.raises(IndexError, match="Request index 999 not found"):
        res.padded_output_tokens(999)

    # 3. 多个 request_idx 列表输入：返回指定的 2D 对齐 Tensor
    subset = res.padded_output_tokens([2, 0], pad_token_id=-1)
    assert subset.shape == (2, 2)
    assert subset.tolist() == [
        [7, -1],
        [1, 2],
    ]

    with pytest.raises(IndexError, match="Request index 100 not found"):
        res.padded_output_tokens([0, 100])

    # 4. 空 sequences
    empty_res = GenerationResult(
        sequences=[],
        metrics=ExecutionMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        memory=MemoryProfile(0, 0, 0, 0, 0),
        trace=GenerationTrace([], []),
        batch_size=0,
    )
    assert empty_res.padded_output_tokens().shape == (0, 0)
    assert empty_res.padded_output_tokens(pad_token_id=123).shape == (0, 0)


def test_generation_result_prompt_throughput_properties():
    """验证 compute_execution_metrics 的 effective_prompt_tok_s 与 padded_prompt_tok_s 计
    算。"""
    metrics = compute_execution_metrics(
        e2e_wall_ms=100.0,
        e2e_model_ms=60.0,
        num_output_tokens=6,
        num_requests=2,
        num_prompt_tokens=100,
        num_padded_prompt_tokens=200,
        prefill_ms=50.0,
    )
    # 100 tokens / (50ms / 1000) = 2000 tokens/s
    assert metrics.effective_prompt_tok_s == 2000.0
    # 200 tokens / (50ms / 1000) = 4000 tokens/s
    assert metrics.padded_prompt_tok_s == 4000.0
    # (100 + 6) tokens / (60ms / 1000)
    assert metrics.total_throughput_tok_s == pytest.approx(106 * 1000.0 / 60.0)

    # prefill_ms 为 0 时安全返回 0.0
    zero_ttft_metrics = compute_execution_metrics(
        e2e_wall_ms=10.0,
        e2e_model_ms=0.0,
        num_output_tokens=2,
        num_requests=2,
        num_prompt_tokens=100,
        num_padded_prompt_tokens=200,
        prefill_ms=0.0,
    )
    assert zero_ttft_metrics.effective_prompt_tok_s == 0.0
    assert zero_ttft_metrics.padded_prompt_tok_s == 0.0
    assert zero_ttft_metrics.total_throughput_tok_s == 0.0

    # 验证 GenerationResult 顶层无伪穿透属性，保持正交领域纯粹性
    batch_info = BatchScheduleInfo(
        padding_efficiency=0.5,
        slot_utilization=1.0,
    )
    res = GenerationResult(
        sequences=[],
        metrics=metrics,
        memory=MemoryProfile(0, 0, 0, 0, 0),
        trace=GenerationTrace([], []),
        batch_size=2,
        batch_info=batch_info,
    )
    assert not hasattr(res, "effective_prompt_tok_s")
    assert not hasattr(res, "padded_prompt_tok_s")
    assert not hasattr(res.batch_info, "effective_prompt_tok_s")
    assert res.metrics.effective_prompt_tok_s == 2000.0


def test_generation_options_immutability_and_defaults(diverse_model_config):
    from mini_infra import EngineConfig, GenerationOptions, generate

    config = EngineConfig()
    prompt = [[1, 2, 3]]

    # 1. 不可变性测试
    opts = GenerationOptions(stop_on_eos=False, pad_token_id=0)
    with pytest.raises(FrozenInstanceError):
        opts.stop_on_eos = True  # type: ignore[misc]

    # 2. options 结构体传参
    res_opts = generate(config, diverse_model_config, "cpu", prompt, 3, options=opts)
    assert len(res_opts.sequences[0].token_ids) == 3

    # 3. 默认 options=None 传参
    res_default = generate(config, diverse_model_config, "cpu", prompt, 3)
    assert len(res_default.sequences[0].token_ids) == 3

    # 4. 不再支持平铺多余关键字参数（严格单一 options 结构体入口）
    with pytest.raises(TypeError):
        generate(config, diverse_model_config, "cpu", prompt, 3, stop_on_eos=False)  # type: ignore[call-arg]


def test_generation_trace_enforces_cpu_tensors():
    """验证 GenerationTrace 强制检查 logits_trace 必须为 CPU 张量契约。"""
    # 1. 正常 CPU 张量传入成功
    cpu_tensor = torch.randn(2, 10, device="cpu")
    trace = GenerationTrace(
        step_latencies_ms=[1.0],
        num_active_tokens_per_step=[2],
        logits_trace=[cpu_tensor],
    )
    assert trace.logits_trace is not None
    assert trace.logits_trace[0].device.type == "cpu"

    # 2. 非 Tensor 对象被拒绝
    with pytest.raises(TypeError, match="torch.Tensor"):
        GenerationTrace(
            step_latencies_ms=[1.0],
            num_active_tokens_per_step=[2],
            logits_trace=[[1.0, 2.0]],  # type: ignore[list-item]
        )

    # 3. 若有 GPU/Meta 等非 CPU 设备，必须抛出 ValueError 拒绝
    meta_tensor = torch.randn(2, 10, device="meta")
    with pytest.raises(ValueError, match="CPU"):
        GenerationTrace(
            step_latencies_ms=[1.0],
            num_active_tokens_per_step=[2],
            logits_trace=[meta_tensor],
        )


def test_generate_captures_first_token_logits_across_all_modes(diverse_model_config):
    """验证 GenerationOptions.logits_capture 在串行、Lockstep 与 Scheduler 路径下统一生
    效。"""
    from mini_infra import (
        BatchingMethod,
        EngineConfig,
        GenerationOptions,
        ScheduleResult,
        generate,
    )
    from mini_infra.config import (
        ChunkedPrefillConfig,
        DenseCacheConfig,
        PagedCacheConfig,
        SchedulerConfig,
    )
    from mini_infra.verification.numerics import first_token_logit_errors
    from mini_infra.worker import open_resource_pool

    prompts = [[1, 2, 3], [4, 5, 6, 7, 8]]
    with open_resource_pool():
        default_res = generate(
            EngineConfig(),
            diverse_model_config,
            "cpu",
            prompts,
            2,
        )
        assert default_res.first_token_logits is None
        assert default_res.trace.logits_trace is None

        first_opts = GenerationOptions(
            eos_token_id=-1,
            stop_on_eos=False,
            logits_capture="first-token",
        )
        serial_res = generate(
            EngineConfig(),
            diverse_model_config,
            "cpu",
            prompts,
            2,
            options=first_opts,
        )
        assert serial_res.first_token_logits is not None
        assert len(serial_res.first_token_logits) == 2
        assert serial_res.trace.logits_trace is None

        all_opts = GenerationOptions(
            eos_token_id=-1,
            stop_on_eos=False,
            logits_capture="all-steps",
        )
        lockstep_all_res = generate(
            EngineConfig(DenseCacheConfig(), batching_method=BatchingMethod.FIXED),
            diverse_model_config,
            "cpu",
            prompts,
            2,
            options=all_opts,
        )
        assert lockstep_all_res.first_token_logits is not None
        assert lockstep_all_res.trace.logits_trace is not None
        assert len(lockstep_all_res.trace.logits_trace) == 2

        configs = (
            EngineConfig(DenseCacheConfig(), batching_method=BatchingMethod.FIXED),
            EngineConfig(DenseCacheConfig(), batching_method=BatchingMethod.CONTINUOUS),
            EngineConfig(
                PagedCacheConfig(block_size=4),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(
                    max_running_requests=2, batching_policy=ChunkedPrefillConfig(4)
                ),
            ),
        )
        for cfg in configs:
            cand_res = generate(
                cfg,
                diverse_model_config,
                "cpu",
                prompts,
                2,
                options=first_opts,
            )
            assert cand_res.first_token_logits is not None
            assert max(first_token_logit_errors(serial_res, cand_res).values()) <= 1e-5

        paged_all_res = generate(
            configs[2],
            diverse_model_config,
            "cpu",
            prompts,
            2,
            options=all_opts,
        )
        assert isinstance(paged_all_res, ScheduleResult)
        assert paged_all_res.first_token_logits is not None
        assert paged_all_res.all_step_logits is not None
        assert len(paged_all_res.all_step_logits) == len(prompts)
        assert all(t.shape[0] == 2 for t in paged_all_res.all_step_logits)
        assert max(first_token_logit_errors(serial_res, paged_all_res).values()) <= 1e-5

    with pytest.raises(ValueError, match="CPU"):
        GenerationResult(
            sequences=[],
            metrics=ExecutionMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            memory=MemoryProfile(0, 0, 0, 0, 0),
            trace=GenerationTrace([], []),
            batch_size=1,
            first_token_logits=(torch.randn(8, device="meta"),),
        )
