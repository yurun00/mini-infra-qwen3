"""单元测试：KV Cache Offloading 四个独立物理层微基准脚本（纯 CPU）。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

from mini_infra.bench.stats import DistributionStats
from mini_infra.config import CudaGraphMode
from mini_infra.model import ModelConfig, Qwen3Config
from mini_infra.worker import CpuPinnedBlockCache, PagedBlockCache, open_resource_pool

_BENCHMARK_DIR = (
    Path(__file__).resolve().parents[2] / "scripts" / "benchmark" / "kv_offloading"
)


def _load_script_module(script_stem: str) -> ModuleType:
    """加载 `scripts/benchmark/kv_offloading/<script_stem>.py`（先预加载共享模块）。"""
    common_name = "_common"
    if common_name not in sys.modules:
        common_spec = importlib.util.spec_from_file_location(
            common_name, _BENCHMARK_DIR / f"{common_name}.py"
        )
        assert common_spec is not None and common_spec.loader is not None
        common_mod = importlib.util.module_from_spec(common_spec)
        sys.modules[common_name] = common_mod
        common_spec.loader.exec_module(common_mod)

    module_name = f"kv_offloading_bench_{script_stem}"
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(
        module_name, _BENCHMARK_DIR / f"{script_stem}.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_transfer_benchmark_cpu_contiguous_and_fragmented(
    diverse_model_config: ModelConfig,
) -> None:
    mod = _load_script_module("transfer")
    tiny_arch: Qwen3Config = diverse_model_config.arch_config

    progress_messages: list[str] = []
    result = mod.run_transfer_benchmark(
        tiny_arch,
        "cpu",
        torch.float32,
        block_size=4,
        block_counts=(1, 4),
        max_blocks=8,
        patterns=("contiguous", "fragmented"),
        warmup=1,
        repeats=2,
        allocation_repeats=2,
        seed=42,
        on_progress=progress_messages.append,
    )

    assert any("[transfer] [1/2]" in msg for msg in progress_messages)
    assert any("[transfer] [2/2]" in msg for msg in progress_messages)
    assert any("flat" in msg for msg in progress_messages)

    assert result.backends == ("torch_copy",)
    assert result.patterns == ("contiguous", "fragmented")
    assert result.unpinned_reference is None
    assert len(result.sweep) == 4

    by_key = {(e.pattern, e.num_blocks): e for e in result.sweep}
    contig_4 = by_key[("contiguous", 4)]
    frag_4 = by_key[("fragmented", 4)]
    assert contig_4.num_coalesced_runs == 1
    assert 1 <= frag_4.num_coalesced_runs <= 4
    for entry in result.sweep:
        assert entry.num_bytes == entry.num_blocks * result.bytes_per_block
        assert entry.d2h_device_ms.median > 0.0
        assert entry.h2d_device_ms.median > 0.0
        assert entry.d2h_gb_per_s > 0.0
        assert entry.h2d_gb_per_s > 0.0

    assert result.flat_reference.num_blocks == 8
    assert result.flat_reference.is_pinned is False
    assert result.flat_reference.d2h_gb_per_s > 0.0
    assert result.flat_reference.h2d_gb_per_s > 0.0
    assert result.pinned_allocation.num_blocks == 8
    assert result.pinned_allocation.is_pinned is False
    assert result.pinned_allocation.wall_ms.median > 0.0

    payload = result.to_dict()
    json.dumps(payload)
    assert payload["unpinned_reference"] is None
    table = mod.format_transfer_table(result)
    assert "torch_copy" in table
    assert "Flat upper bound" in table
    assert "Pre-allocation" in table

    # 额外覆盖 CUDA 下 Flat unpinned 汇总行格式化
    cuda_result = mod.TransferBenchmarkResult(
        device="cuda:0",
        dtype="bfloat16",
        block_size=16,
        bytes_per_block=1024 * 1024,
        max_blocks=8,
        warmup=1,
        repeats=2,
        backends=("cu_memcpy_batch",),
        patterns=("contiguous",),
        sweep=(),
        flat_reference=mod.FlatCopyReference(
            num_blocks=8,
            num_bytes=8 * 1024 * 1024,
            is_pinned=True,
            d2h_device_ms=DistributionStats.from_samples([0.8]),
            h2d_device_ms=DistributionStats.from_samples([0.9]),
            d2h_gb_per_s=10.5,
            h2d_gb_per_s=9.3,
        ),
        unpinned_reference=mod.FlatCopyReference(
            num_blocks=8,
            num_bytes=8 * 1024 * 1024,
            is_pinned=False,
            d2h_device_ms=DistributionStats.from_samples([2.5]),
            h2d_device_ms=DistributionStats.from_samples([2.4]),
            d2h_gb_per_s=3.4,
            h2d_gb_per_s=3.5,
        ),
        pinned_allocation=mod.PinnedAllocationStats(
            num_blocks=8,
            num_bytes=8 * 1024 * 1024,
            is_pinned=True,
            wall_ms=DistributionStats.from_samples([12.0]),
        ),
    )
    cuda_table = mod.format_transfer_table(cuda_result)
    assert "Flat upper bound (8 blocks" in cuda_table
    assert "pinned)" in cuda_table
    assert "Flat unpinned (8 blocks" in cuda_table

    with pytest.raises(ValueError, match="block_size"):
        mod.run_transfer_benchmark(tiny_arch, "cpu", torch.float32, block_size=0)
    with pytest.raises(ValueError, match="max_blocks"):
        mod.run_transfer_benchmark(tiny_arch, "cpu", torch.float32, max_blocks=0)
    with pytest.raises(ValueError, match="block_counts"):
        mod.run_transfer_benchmark(
            tiny_arch, "cpu", torch.float32, block_counts=(32,), max_blocks=8
        )
    with pytest.raises(ValueError, match="未知传输模式"):
        mod.run_transfer_benchmark(
            tiny_arch,
            "cpu",
            torch.float32,
            block_counts=(1,),
            max_blocks=4,
            patterns=("unknown",),
        )
    with pytest.raises(ValueError, match="不可用"):
        mod.run_transfer_benchmark(
            tiny_arch,
            "cpu",
            torch.float32,
            block_counts=(1,),
            max_blocks=4,
            backends=("cu_memcpy_batch",),
        )
    with pytest.raises(ValueError, match="不能为空"):
        mod.run_transfer_benchmark(
            tiny_arch,
            "cpu",
            torch.float32,
            block_counts=(1,),
            max_blocks=4,
            backends=(),
        )

    defaults = mod.parse_args([])
    assert defaults.dtype == "bfloat16"
    assert defaults.backends is None
    assert defaults.max_blocks == 256
    parsed = mod.parse_args(
        [
            "--backends",
            "cu_memcpy_batch",
            "torch_copy",
            "--block-counts",
            "1",
            "16",
            "--patterns",
            "fragmented",
            "--max-blocks",
            "128",
        ]
    )
    assert parsed.backends == ["cu_memcpy_batch", "torch_copy"]
    assert parsed.block_counts == [1, 16]
    assert parsed.patterns == ["fragmented"]
    assert parsed.max_blocks == 128


def test_overlap_benchmark_cpu_guard_formatting_and_cli(
    diverse_model_config: ModelConfig,
) -> None:
    mod = _load_script_module("overlap")
    with pytest.raises(ValueError, match="仅支持 CUDA"):
        mod.run_overlap_benchmark(diverse_model_config.arch_config, "cpu", torch.float32)

    stat = DistributionStats.from_samples([2.0, 2.2, 2.1])
    entry = mod.GemmOverlapEntry(
        backend="cu_memcpy_batch",
        direction="bidirectional",
        num_blocks=64,
        total_moved_bytes=64 * 2 * 1024 * 1024,
        copy_alone_ms=stat,
        compute_alone_ms=stat,
        serial_ms=DistributionStats.from_samples([4.2, 4.4]),
        concurrent_ms=DistributionStats.from_samples([2.5, 2.6]),
        copy_during_concurrency_ms=stat,
        compute_during_concurrency_ms=stat,
        overlap_efficiency=0.78,
        concurrent_vs_serial_speedup=1.68,
        copy_slowdown=1.02,
        compute_slowdown=1.01,
    )
    result = mod.OverlapBenchmarkResult(
        device="cuda:0",
        dtype="bfloat16",
        block_size=16,
        bytes_per_block=1024 * 1024,
        matrix_size=2048,
        compute_repeats=16,
        warmup=3,
        repeats=10,
        backends=("cu_memcpy_batch",),
        directions=("bidirectional",),
        entries=(entry,),
    )
    payload = result.to_dict()
    json.dumps(payload)
    table = mod.format_overlap_table(result)
    assert "cu_memcpy_batch" in table
    assert "bidirectional" in table
    assert "78.0%" in table

    defaults = mod.parse_args([])
    assert defaults.dtype == "bfloat16"
    assert defaults.matrix_size == 2048
    assert defaults.compute_repeats == 16
    parsed = mod.parse_args(
        [
            "--backends",
            "cu_memcpy_batch",
            "triton_batch",
            "--block-counts",
            "16",
            "64",
            "--directions",
            "d2h",
            "bidirectional",
        ]
    )
    assert parsed.backends == ["cu_memcpy_batch", "triton_batch"]
    assert parsed.block_counts == [16, 64]
    assert parsed.directions == ["d2h", "bidirectional"]


def test_decode_stall_benchmark_cpu_guard_formatting_and_cli(
    diverse_model_config: ModelConfig,
) -> None:
    mod = _load_script_module("decode_stall")
    with pytest.raises(ValueError, match="仅支持 CUDA"):
        mod.run_decode_stall_benchmark(diverse_model_config, "cpu")

    entry = mod.DecodeStallEntry(
        backend="cu_memcpy_batch",
        control_decode_wall_ms=DistributionStats.from_samples([10.0]),
        control_decode_model_ms=DistributionStats.from_samples([9.5]),
        sync_copy_wall_ms=DistributionStats.from_samples([6.0]),
        sync_total_wall_ms=DistributionStats.from_samples([16.0]),
        sync_stall_increment_ms=6.0,
        async_decode_wall_ms=DistributionStats.from_samples([10.2]),
        async_decode_model_ms=DistributionStats.from_samples([9.7]),
        async_total_wall_ms=DistributionStats.from_samples([11.0]),
        async_decode_slowdown_ms=0.2,
        async_vs_sync_speedup=16.0 / 11.0,
        async_hidden_stall_ratio=1.0 - 1.0 / 6.0,
    )
    result = mod.DecodeStallBenchmarkResult(
        device="cuda:0",
        dtype="bfloat16",
        block_size=16,
        bytes_per_block=1024 * 1024,
        context_tokens=512,
        copy_blocks_each_direction=32,
        copy_bytes_each_direction=32 * 1024 * 1024,
        attention_backend="flash",
        cudagraph_mode=CudaGraphMode.NONE,
        warmup=3,
        repeats=10,
        backends=("cu_memcpy_batch",),
        entries=(entry,),
    )
    payload = result.to_dict()
    json.dumps(payload)
    table = mod.format_decode_stall_table(result)
    assert "ModelRunner Decode Stall" in table
    assert "cu_memcpy_batch" in table
    assert "+6.00" in table
    assert "+0.20" in table

    defaults = mod.parse_args([])
    assert defaults.attention_backend == "flash"
    assert defaults.cudagraph_mode == "full-and-piecewise"
    assert defaults.context_tokens == 512
    parsed = mod.parse_args(
        [
            "--context-tokens",
            "1024",
            "--backends",
            "cu_memcpy_batch",
            "--cudagraph-mode",
            "full-decode",
        ]
    )
    assert parsed.context_tokens == 1024
    assert parsed.backends == ["cu_memcpy_batch"]
    assert parsed.cudagraph_mode == "full-decode"


def test_recovery_benchmark_cpu_all_modes_validation_and_cli(
    diverse_model_config: ModelConfig,
) -> None:
    mod = _load_script_module("recovery")
    progress_messages: list[str] = []
    with open_resource_pool():
        result = mod.run_recovery_benchmark(
            diverse_model_config,
            "cpu",
            lengths=(8, 16),
            block_size=4,
            token_budget=16,
            attention_backend="eager",
            modes=("recompute_only", "l2_sync_load", "l2_async_load"),
            warmup=0,
            repeats=2,
            seed=12,
            on_progress=progress_messages.append,
        )

    assert any("[recovery] [1/6]" in msg for msg in progress_messages)
    assert any("[recovery] [6/6]" in msg and "完成" in msg for msg in progress_messages)

    assert result.lengths == (8, 16)
    assert result.modes == ("recompute_only", "l2_sync_load", "l2_async_load")
    assert len(result.entries) == 6
    assert len(result.length_summaries) == 2

    for entry in result.entries:
        assert entry.revisit_l1_hit_tokens == 0
        assert entry.makespan_ms.median > 0.0
        assert entry.revisit_recovery_ms.median > 0.0
        if entry.mode == "recompute_only":
            assert entry.cpu_num_blocks is None
            assert entry.revisit_l2_hit_tokens == 0
            assert entry.transfer_backend is None
            assert entry.load_transfer_ms.median == 0.0
        else:
            assert entry.cpu_num_blocks is not None
            assert entry.revisit_l2_hit_tokens == entry.context_tokens
            assert entry.transfer_backend == "torch_copy"
            assert entry.store_transfer_ms.median > 0.0
            assert entry.load_transfer_ms.median > 0.0
            assert entry.load_gb_per_s.median > 0.0
            assert 0.0 <= entry.hidden_transfer_ratio.median <= 1.0

    for summary in result.length_summaries:
        assert summary.recompute_recovery_ms > 0.0
        assert summary.sync_load_recovery_ms is not None
        assert summary.async_load_recovery_ms is not None
        assert summary.sync_load_speedup is not None and summary.sync_load_speedup > 0.0
        assert summary.async_load_speedup is not None and summary.async_load_speedup > 0.0
        assert summary.l2_roundtrip_ms is not None and summary.l2_roundtrip_ms > 0.0
        assert summary.recompute_vs_roundtrip_ratio is not None

    payload = result.to_dict()
    json.dumps(payload)
    table = mod.format_recovery_table(result)
    assert "recompute_only" in table
    assert "l2_sync_load" in table
    assert "l2_async_load" in table
    assert "Crossover context tokens" in table

    with pytest.raises(ValueError, match="block_size 必须 >= 2"):
        mod.run_recovery_benchmark(
            diverse_model_config,
            "cpu",
            lengths=(4,),
            block_size=1,
            attention_backend="eager",
        )
    with pytest.raises(ValueError, match="正整数倍"):
        mod.run_recovery_benchmark(
            diverse_model_config,
            "cpu",
            lengths=(6,),
            block_size=4,
            attention_backend="eager",
        )
    with pytest.raises(ValueError, match="仅支持 CUDA"):
        mod.run_recovery_benchmark(
            diverse_model_config,
            "cpu",
            lengths=(8,),
            block_size=4,
            attention_backend="eager",
            cudagraph_mode="full-decode",
        )
    with pytest.raises(ValueError, match="modes"):
        mod.run_recovery_benchmark(
            diverse_model_config,
            "cpu",
            lengths=(8,),
            block_size=4,
            attention_backend="eager",
            modes=("invalid_mode",),
        )

    defaults = mod.parse_args([])
    assert defaults.attention_backend == "flash"
    assert defaults.cudagraph_mode == "full-and-piecewise"
    assert defaults.lengths == [256, 512, 1024, 2048, 4096]
    parsed = mod.parse_args(
        [
            "--lengths",
            "256",
            "512",
            "--modes",
            "recompute_only",
            "l2_async_load",
            "--cudagraph-mode",
            "full-decode",
        ]
    )
    assert parsed.lengths == [256, 512]
    assert parsed.modes == ["recompute_only", "l2_async_load"]
    assert parsed.cudagraph_mode == "full-decode"


def test_fill_cache_deterministic_enforces_matching_usable_blocks() -> None:
    _load_script_module("transfer")
    common_mod = sys.modules["_common"]
    gpu_cache = PagedBlockCache(
        num_layers=2,
        num_blocks=5,  # 4 个有效块（block 0 为 null block）
        block_size=4,
        num_kv_heads=2,
        head_dim=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    cpu_cache = CpuPinnedBlockCache(
        num_layers=2,
        num_cpu_blocks=4,
        block_size=4,
        num_kv_heads=2,
        head_dim=8,
        dtype=torch.float32,
        is_pinned=False,
    )
    common_mod.fill_cache_deterministic(gpu_cache, cpu_cache, seed=7)
    for (gpu_k, gpu_v), (cpu_k, cpu_v) in zip(gpu_cache.kv_pools, cpu_cache.kv_pools):
        assert torch.count_nonzero(gpu_k[0]) == 0
        assert torch.count_nonzero(gpu_v[0]) == 0
        assert torch.equal(gpu_k[1:], cpu_k)
        assert torch.equal(gpu_v[1:], cpu_v)

    larger_cpu_cache = CpuPinnedBlockCache(
        num_layers=2,
        num_cpu_blocks=6,
        block_size=4,
        num_kv_heads=2,
        head_dim=8,
        dtype=torch.float32,
        is_pinned=False,
    )
    with pytest.raises(ValueError, match="1:1 对等微基准池"):
        common_mod.fill_cache_deterministic(gpu_cache, larger_cpu_cache, seed=7)
