"""Phase 2 GPU 专项测试：cuMemcpyBatchAsync / Triton 批量拷贝逐位一致性、跨流
sync_load wait_event 无竞态与 CUDA Worker 闭环。"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import pytest
import torch

from mini_infra.config import (
    BatchingMethod,
    CudaGraphMode,
    EngineConfig,
    KVOffloadingConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
)
from mini_infra.kv_transfer import (
    KVConnectorMetadata,
    LoadJobSpec,
    StoreJobSpec,
)
from mini_infra.verification.smoke import build_tiny_model, save_model_dir
from mini_infra.worker import (
    TRANSFER_BACKEND_KINDS,
    BlockTableUpdate,
    CpuGpuOffloadingHandler,
    CpuPinnedBlockCache,
    CuMemcpyBatchCopyBackend,
    OffloadingConnectorWorker,
    PagedBlockCache,
    SeqInput,
    TransferBackendKind,
    TritonBatchCopyBackend,
    Worker,
    available_batch_copy_backends,
    create_batch_copy_backend,
)

pytestmark = pytest.mark.gpu


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA GPU 环境")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize(
    "backend_name",
    TRANSFER_BACKEND_KINDS,
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.float16],
)
def test_gpu_batch_copy_backends_bit_exact(
    backend_name: TransferBackendKind,
    dtype: torch.dtype,
) -> None:
    device = _require_cuda()
    if backend_name not in available_batch_copy_backends(device):
        pytest.skip(f"当前环境不支持拷贝后端 {backend_name}")

    torch.manual_seed(2026)
    num_layers = 4
    gpu_cache = PagedBlockCache(
        num_layers=num_layers,
        num_blocks=10,
        block_size=16,
        num_kv_heads=4,
        head_dim=32,
        dtype=dtype,
        device=device,
    )
    cpu_cache = CpuPinnedBlockCache(
        num_layers=num_layers,
        num_cpu_blocks=8,
        block_size=16,
        num_kv_heads=4,
        head_dim=32,
        dtype=dtype,
        is_pinned=True,
    )
    originals: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer_idx in range(num_layers):
        gpu_k, gpu_v = gpu_cache.kv_pools[layer_idx]
        gpu_k[1:].normal_()
        gpu_v[1:].normal_()
        originals.append((gpu_k.detach().cpu().clone(), gpu_v.detach().cpu().clone()))
    torch.cuda.synchronize(device)

    backend = create_batch_copy_backend(
        gpu_cache, cpu_cache, preferred_backend=backend_name
    )
    assert backend.backend_name == backend_name
    stream = torch.cuda.Stream(device=device)

    # 混合连续段 + 非连续散点 + 逆序块号
    src_gpu_blocks = (1, 2, 3, 7, 5, 4)
    dst_cpu_blocks = (0, 1, 2, 6, 4, 3)
    reload_gpu_blocks = (8, 9, 2, 6, 1, 3)

    # 1. D2H
    backend.copy_blocks(src_gpu_blocks, dst_cpu_blocks, is_h2d=False, stream=stream)
    stream.synchronize()
    for layer_idx in range(num_layers):
        orig_k, orig_v = originals[layer_idx]
        cpu_k, cpu_v = cpu_cache.kv_pools[layer_idx]
        for gpu_id, cpu_id in zip(src_gpu_blocks, dst_cpu_blocks):
            assert torch.equal(cpu_k[cpu_id], orig_k[gpu_id])
            assert torch.equal(cpu_v[cpu_id], orig_v[gpu_id])

    # 2. 覆写 GPU -> H2D
    for layer_idx in range(num_layers):
        gpu_k, gpu_v = gpu_cache.kv_pools[layer_idx]
        gpu_k[1:].zero_()
        gpu_v[1:].zero_()
    torch.cuda.synchronize(device)

    backend.copy_blocks(dst_cpu_blocks, reload_gpu_blocks, is_h2d=True, stream=stream)
    stream.synchronize()
    for layer_idx in range(num_layers):
        orig_k, orig_v = originals[layer_idx]
        gpu_k, gpu_v = gpu_cache.kv_pools[layer_idx]
        gpu_k_cpu = gpu_k.detach().cpu()
        gpu_v_cpu = gpu_v.detach().cpu()
        for orig_gpu_id, new_gpu_id in zip(src_gpu_blocks, reload_gpu_blocks):
            assert torch.equal(gpu_k_cpu[new_gpu_id], orig_k[orig_gpu_id])
            assert torch.equal(gpu_v_cpu[new_gpu_id], orig_v[orig_gpu_id])
        assert not gpu_k_cpu[0].any() and not gpu_v_cpu[0].any()

    backend.close()


def test_gpu_triton_unaligned_byte_block_copy() -> None:
    """验证 TritonBatchCopyBackend 在 block_nbytes 非 4 字节对齐时的逐字节回落通路。"""
    device = _require_cuda()
    if not TritonBatchCopyBackend.is_available():
        pytest.skip("当前环境未安装 Triton")

    # block_size=1, num_kv_heads=1, head_dim=3, float16 => 6 bytes (% 4 != 0)
    gpu_cache = PagedBlockCache(
        num_layers=2,
        num_blocks=4,
        block_size=1,
        num_kv_heads=1,
        head_dim=3,
        dtype=torch.float16,
        device=device,
    )
    cpu_cache = CpuPinnedBlockCache(
        num_layers=2,
        num_cpu_blocks=3,
        block_size=1,
        num_kv_heads=1,
        head_dim=3,
        dtype=torch.float16,
        is_pinned=True,
    )
    torch.manual_seed(99)
    for gpu_k, gpu_v in gpu_cache.kv_pools:
        gpu_k[1:].normal_()
        gpu_v[1:].normal_()
    torch.cuda.synchronize(device)

    backend = create_batch_copy_backend(
        gpu_cache, cpu_cache, preferred_backend="triton_batch"
    )
    stream = torch.cuda.Stream(device=device)
    backend.copy_blocks((1, 2), (0, 2), is_h2d=False, stream=stream)
    stream.synchronize()
    for (gpu_k, gpu_v), (cpu_k, cpu_v) in zip(gpu_cache.kv_pools, cpu_cache.kv_pools):
        assert torch.equal(cpu_k[0], gpu_k[1].cpu())
        assert torch.equal(cpu_v[2], gpu_v[2].cpu())
    backend.close()


def test_gpu_sync_load_cross_stream_wait_event_no_race() -> None:
    """高负载交替模式验证 sync_load 的纯 GPU 侧 compute_stream.wait_event 零数据竞争。"""
    device = _require_cuda()
    num_layers = 16
    num_transfer_blocks = 8
    gpu_cache = PagedBlockCache(
        num_layers=num_layers,
        num_blocks=num_transfer_blocks + 2,
        block_size=16,
        num_kv_heads=8,
        head_dim=64,
        dtype=torch.float32,
        device=device,
    )
    connector = OffloadingConnectorWorker(
        gpu_cache, num_cpu_blocks=num_transfer_blocks * 2
    )
    assert isinstance(connector._handler, CpuGpuOffloadingHandler)
    assert connector.is_cpu_pinned is True
    if CuMemcpyBatchCopyBackend.is_available():
        assert connector.transfer_backend == "cu_memcpy_batch"

    try:
        # 准备两组截然不同的 CPU 模板（A = +pattern, B = -pattern）
        assert connector._cpu_cache is not None
        for layer_idx in range(num_layers):
            cpu_k, cpu_v = connector._cpu_cache.kv_pools[layer_idx]
            cpu_k[:num_transfer_blocks].fill_(float(layer_idx + 1))
            cpu_v[:num_transfer_blocks].fill_(float(layer_idx + 101))
            cpu_k[num_transfer_blocks:].fill_(float(-(layer_idx + 1)))
            cpu_v[num_transfer_blocks:].fill_(float(-(layer_idx + 101)))

        gpu_ids = tuple(range(1, num_transfer_blocks + 1))
        cpu_ids_a = tuple(range(num_transfer_blocks))
        cpu_ids_b = tuple(range(num_transfer_blocks, num_transfer_blocks * 2))

        for iter_idx in range(12):
            use_a = iter_idx % 2 == 0
            sign = 1.0 if use_a else -1.0
            meta = KVConnectorMetadata(
                load_jobs=(
                    LoadJobSpec(
                        job_id=iter_idx + 1,
                        cpu_block_ids=cpu_ids_a if use_a else cpu_ids_b,
                        gpu_block_ids=gpu_ids,
                        is_async=False,
                    ),
                )
            )
            connector.bind_connector_metadata(meta)
            connector.start_load_kv()
            connector.clear_connector_metadata()

            # 紧接在默认 compute_stream 上读取全部目标 GPU 块（无任何 CPU sync）：
            # 若 wait_event 失效，旧值与新值会混写导致 min/max 断言立即暴露竞态。
            for layer_idx in range(num_layers):
                gpu_k, gpu_v = gpu_cache.kv_pools[layer_idx]
                expected_k = sign * float(layer_idx + 1)
                expected_v = sign * float(layer_idx + 101)
                assert torch.equal(
                    gpu_k[1 : num_transfer_blocks + 1],
                    torch.full_like(gpu_k[1 : num_transfer_blocks + 1], expected_k),
                )
                assert torch.equal(
                    gpu_v[1 : num_transfer_blocks + 1],
                    torch.full_like(gpu_v[1 : num_transfer_blocks + 1], expected_v),
                )
            out = connector.get_finished()
            assert out.finished_load_job_ids == (iter_idx + 1,)
            assert out.loaded_blocks == num_transfer_blocks
            assert out.load_transfer_ms > 0.0
            assert out.wait_ms >= out.load_transfer_ms * 0.9
    finally:
        connector.close()


def test_gpu_sync_load_wait_ms_captures_queue_stall_without_corrupting_bandwidth() -> (
    None
):
    """验证前序未完大块 async_load 与后续小块 sync_load 共享 load_stream 时：
    - sync_load 的 wait_ms（ready_event -> end_event）精确包含队头排队等待，且多笔
      sync_load 不重复计费；
    - load_transfer_ms（start_event -> end_event）保持纯 DMA 硬件耗时，不污染带宽。"""
    device = _require_cuda()
    num_layers = 24
    big_blocks = 32
    small_blocks = 1
    gpu_cache = PagedBlockCache(
        num_layers=num_layers,
        num_blocks=big_blocks + small_blocks * 2 + 2,
        block_size=16,
        num_kv_heads=8,
        head_dim=128,
        dtype=torch.float16,
        device=device,
    )
    connector = OffloadingConnectorWorker(
        gpu_cache, num_cpu_blocks=big_blocks + small_blocks * 2
    )
    try:
        # 1. 先单独测量 1 块 sync_load 在空载 load_stream 上的纯 DMA 基线耗时
        warmup_meta = KVConnectorMetadata(
            load_jobs=(
                LoadJobSpec(
                    job_id=1,
                    cpu_block_ids=(0,),
                    gpu_block_ids=(1,),
                    is_async=False,
                ),
            )
        )
        connector.bind_connector_metadata(warmup_meta)
        connector.start_load_kv()
        connector.clear_connector_metadata()
        solo_out = connector.get_finished()
        assert solo_out.finished_load_job_ids == (1,)
        assert solo_out.load_transfer_ms > 0.0
        assert solo_out.wait_ms >= solo_out.load_transfer_ms * 0.9

        # 2. 先发射大块 async_load，紧接着在同条 load_stream 追加 2 笔小块 sync_load
        async_meta = KVConnectorMetadata(
            load_jobs=(
                LoadJobSpec(
                    job_id=2,
                    cpu_block_ids=tuple(range(big_blocks)),
                    gpu_block_ids=tuple(range(1, big_blocks + 1)),
                    is_async=True,
                ),
            )
        )
        connector.bind_connector_metadata(async_meta)
        connector.start_load_kv()
        connector.clear_connector_metadata()

        sync_meta = KVConnectorMetadata(
            load_jobs=(
                LoadJobSpec(
                    job_id=3,
                    cpu_block_ids=(big_blocks,),
                    gpu_block_ids=(big_blocks + 1,),
                    is_async=False,
                ),
                LoadJobSpec(
                    job_id=4,
                    cpu_block_ids=(big_blocks + 1,),
                    gpu_block_ids=(big_blocks + 2,),
                    is_async=False,
                ),
            )
        )
        connector.bind_connector_metadata(sync_meta)
        connector.start_load_kv()
        connector.clear_connector_metadata()

        out = connector.get_finished()
        assert out.finished_load_job_ids == (2, 3, 4)
        assert out.loaded_blocks == big_blocks + small_blocks * 2
        # wait_ms 须捕捉到前序大块 async_load 的队头等待（显著大于两笔 1 块单独 DMA）
        assert out.wait_ms > solo_out.load_transfer_ms * 4.0
        # 多笔 sync_load 严禁重复计费队头等待，总 wait_ms 不得大幅超过全部 DMA 总耗时
        assert out.wait_ms <= out.load_transfer_ms * 1.35 + 0.5
    finally:
        connector.close()


def test_gpu_worker_roundtrip_store_overwrite_sync_load_logits_parity(
    tmp_path: Path,
) -> None:
    """在真实 CUDA 设备上验证 Worker 单步 Store -> 覆写 GPU -> 单步 sync_load + 前向的
    float32 Logits 数值等价性，以及异步 D2H / H2D 排空统计。"""
    device = _require_cuda()
    model = build_tiny_model()
    model.config = dataclasses.replace(model.config, tie_word_embeddings=False)
    gen = torch.Generator().manual_seed(2025)
    model.lm_head.weight = torch.nn.Parameter(
        torch.randn(model.lm_head.weight.shape, generator=gen)
    )
    model_config = save_model_dir(model, tmp_path / "gpu_tiny_diverse")

    block_size = 4
    prompt = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
    engine_config = EngineConfig(
        kv_cache_config=PagedCacheConfig(
            block_size=block_size, is_prefix_caching_enabled=True
        ),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(batching_policy=RaggedBatchConfig(16)),
        kv_offloading_config=KVOffloadingConfig(num_cpu_blocks=8),
    )

    worker = Worker(engine_config, model_config, device)
    try:
        worker.initialize_input_batch(4, max_num_reqs=2, max_num_tokens=16)
        specs = worker.initialize_kv_cache(num_blocks=10)
        assert specs.is_cpu_pinned is True
        assert specs.cpu_offload is not None
        assert specs.total_bytes == specs.target.total_bytes
        if CuMemcpyBatchCopyBackend.is_available():
            assert specs.offload_transfer_backend == "cu_memcpy_batch"

        # 1. 基线整段 Prefill（batch_slot_idx=0，块 1..3）并异步 Store 前两块至 CPU
        ref_out = worker.execute_model(
            [SeqInput(batch_slot_idx=0, token_ids=prompt, start_pos=0)],
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=((0, (1, 2, 3)),)
            ),
            should_capture_logits=True,
            kv_connector_metadata=KVConnectorMetadata(
                store_jobs=(
                    StoreJobSpec(job_id=1, gpu_block_ids=(1, 2), cpu_block_ids=(0, 1)),
                )
            ),
        )
        assert ref_out.captured_logits is not None
        assert ref_out.kv_connector_output is not None
        store_done_ids = list(ref_out.kv_connector_output.finished_store_job_ids)
        store_ms_total = ref_out.kv_connector_output.store_transfer_ms
        stored_blocks_total = ref_out.kv_connector_output.stored_blocks
        if 1 not in store_done_ids:
            drain_store = worker.drain_kv_transfers()
            assert drain_store is not None
            store_done_ids.extend(drain_store.finished_store_job_ids)
            store_ms_total += drain_store.store_transfer_ms
            stored_blocks_total += drain_store.stored_blocks
        assert store_done_ids == [1]
        assert stored_blocks_total == 2
        assert store_ms_total > 0.0

        # 2. 破坏 GPU 全部非 null 块
        for key_pool, val_pool in worker.model_runner._require_block_cache().kv_pools:
            key_pool[1:].fill_(777.0)
            val_pool[1:].fill_(-777.0)
        torch.cuda.synchronize(device)

        # 3. 经 sync_load 恢复至新 GPU 块 (5, 6)，并在同一步完成后缀 Prefill
        loaded_out = worker.execute_model(
            [
                SeqInput(
                    batch_slot_idx=1,
                    token_ids=prompt[8:],
                    start_pos=8,
                    num_sampled_tokens=1,
                )
            ],
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=((1, (5, 6, 7)),),
                retired_batch_slots=(0,),
            ),
            should_capture_logits=True,
            kv_connector_metadata=KVConnectorMetadata(
                load_jobs=(
                    LoadJobSpec(
                        job_id=2,
                        cpu_block_ids=(0, 1),
                        gpu_block_ids=(5, 6),
                        is_async=False,
                    ),
                )
            ),
        )
        assert loaded_out.captured_logits is not None
        assert loaded_out.kv_connector_output is not None
        assert loaded_out.kv_connector_output.finished_load_job_ids == (2,)
        assert loaded_out.kv_connector_output.loaded_blocks == 2
        assert loaded_out.kv_connector_output.load_transfer_ms > 0.0
        assert loaded_out.next_tokens == ref_out.next_tokens
        torch.testing.assert_close(
            loaded_out.captured_logits, ref_out.captured_logits, atol=1e-4, rtol=0
        )

        # 4. 异步 H2D + 0-token 纯传输等待步
        async_out = worker.execute_model(
            (),
            block_table_update=BlockTableUpdate(retired_batch_slots=(1,)),
            kv_connector_metadata=KVConnectorMetadata(
                load_jobs=(
                    LoadJobSpec(
                        job_id=3,
                        cpu_block_ids=(0, 1),
                        gpu_block_ids=(8, 9),
                        is_async=True,
                    ),
                )
            ),
        )
        assert async_out.next_tokens == []
        assert async_out.model_ms == 0.0
        assert async_out.kv_connector_output is not None
        assert async_out.kv_connector_output.finished_load_job_ids == (3,)
        assert async_out.kv_connector_output.loaded_blocks == 2
    finally:
        worker.close()


def test_gpu_worker_cudagraph_full_decode_with_kv_offloading(tmp_path: Path) -> None:
    """验证 Full Decode CUDA Graph 录制与重放与 KV Offloading（sync_load + store）
    正交。"""
    device = _require_cuda()
    model = build_tiny_model()
    model.config = dataclasses.replace(model.config, tie_word_embeddings=False)
    gen = torch.Generator().manual_seed(2027)
    model.lm_head.weight = torch.nn.Parameter(
        torch.randn(model.lm_head.weight.shape, generator=gen)
    )
    model_config = save_model_dir(model, tmp_path / "gpu_tiny_cg")

    prompt = [3, 5, 7, 9, 11, 13, 15, 17]  # 2 个满块 (block_size=4)
    engine_config = EngineConfig(
        kv_cache_config=PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(batching_policy=RaggedBatchConfig(16)),
        cudagraph_mode=CudaGraphMode.FULL_DECODE,
        kv_offloading_config=KVOffloadingConfig(num_cpu_blocks=6),
    )

    worker = Worker(engine_config, model_config, device)
    try:
        with torch.inference_mode():
            worker.initialize_input_batch(4, max_num_reqs=2, max_num_tokens=16)
            worker.initialize_kv_cache(num_blocks=10)
            worker.capture_model()

            # Prefill 2 满块并卸载至 CPU (0, 1)，再跑 1 步 Full Decode 图取参考 Logits
            prefill_out = worker.execute_model(
                [SeqInput(batch_slot_idx=0, token_ids=prompt, start_pos=0)],
                block_table_update=BlockTableUpdate(
                    new_blocks_by_batch_slot=((0, (1, 2)),)
                ),
                kv_connector_metadata=KVConnectorMetadata(
                    store_jobs=(
                        StoreJobSpec(
                            job_id=1, gpu_block_ids=(1, 2), cpu_block_ids=(0, 1)
                        ),
                    )
                ),
            )
            next_tok = prefill_out.next_tokens[0]
            ref_decode = worker.execute_model(
                [SeqInput(batch_slot_idx=0, token_ids=(next_tok,), start_pos=8)],
                block_table_update=BlockTableUpdate(
                    new_blocks_by_batch_slot=((0, (3,)),)
                ),
                should_capture_logits=True,
            )
            assert ref_decode.executed_cudagraph_mode is CudaGraphMode.FULL_DECODE
            assert ref_decode.captured_logits is not None
            worker.drain_kv_transfers()

            # 破坏 GPU 块，经 sync_load 恢复至 (5, 6) 并在同一步重放 Full Decode 图
            for key_pool, val_pool in worker.model_runner._require_block_cache().kv_pools:
                key_pool[1:].fill_(555.0)
                val_pool[1:].fill_(-555.0)
            torch.cuda.synchronize(device)

            reloaded_decode = worker.execute_model(
                [SeqInput(batch_slot_idx=1, token_ids=(next_tok,), start_pos=8)],
                block_table_update=BlockTableUpdate(
                    new_blocks_by_batch_slot=((1, (5, 6, 7)),),
                    retired_batch_slots=(0,),
                ),
                should_capture_logits=True,
                kv_connector_metadata=KVConnectorMetadata(
                    load_jobs=(
                        LoadJobSpec(
                            job_id=2,
                            cpu_block_ids=(0, 1),
                            gpu_block_ids=(5, 6),
                            is_async=False,
                        ),
                    )
                ),
            )
            assert reloaded_decode.executed_cudagraph_mode is CudaGraphMode.FULL_DECODE
            assert reloaded_decode.captured_logits is not None
            assert reloaded_decode.kv_connector_output is not None
            assert reloaded_decode.kv_connector_output.finished_load_job_ids == (2,)
            assert reloaded_decode.next_tokens == ref_decode.next_tokens
            torch.testing.assert_close(
                reloaded_decode.captured_logits,
                ref_decode.captured_logits,
                atol=1e-4,
                rtol=0,
            )
    finally:
        worker.close()


def test_gpu_model_runner_output_copy_stream_avoids_dual_ce_prepare_stall(
    tmp_path: Path,
) -> None:
    """验证 ModelRunner 在独立 output_copy_stream 上执行步尾 D2H 回传，避免 compute_stream
    粘滞到 D2H Copy Engine 并在双引擎并发时阻塞下一步定时事件与小元数据 H2D。"""
    device = _require_cuda()
    model = build_tiny_model()
    model_config = save_model_dir(model, tmp_path / "gpu_tiny_out_stream")

    engine_config = EngineConfig(
        kv_cache_config=PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(batching_policy=RaggedBatchConfig(16)),
    )
    worker = Worker(engine_config, model_config, device)
    try:
        runner = worker.model_runner
        compute_stream = torch.cuda.current_stream(device)
        assert runner._output_copy_stream is not None
        assert runner._output_copy_stream.cuda_stream != compute_stream.cuda_stream

        with torch.inference_mode():
            worker.initialize_input_batch(4, max_num_reqs=2, max_num_tokens=16)
            worker.initialize_kv_cache(num_blocks=8)
            out = runner.execute_model(
                [SeqInput(batch_slot_idx=0, token_ids=(3, 5, 7, 9), start_pos=0)],
                block_table_update=BlockTableUpdate(
                    new_blocks_by_batch_slot=((0, (1,)),)
                ),
                should_capture_logits=True,
            )
            assert len(out.next_tokens) == 1
            assert out.captured_logits is not None
            assert out.captured_logits.device.type == "cpu"

            # 构造双流大块 D2H（64 MiB）+ H2D（64 MiB）模拟后台 store_stream + load_stream
            n_elems = 16 * 1024 * 1024  # 64 MiB (int32)
            gpu_d2h = torch.empty(n_elems, dtype=torch.int32, device=device)
            cpu_d2h = torch.empty(n_elems, dtype=torch.int32, pin_memory=True)
            cpu_h2d = torch.empty(n_elems, dtype=torch.int32, pin_memory=True)
            gpu_h2d = torch.empty(n_elems, dtype=torch.int32, device=device)
            meta_cpu = torch.zeros(384, dtype=torch.long, pin_memory=True)  # 3,072 B
            meta_gpu = torch.zeros(384, dtype=torch.long, device=device)

            store_stream = torch.cuda.Stream(device=device)
            load_stream = torch.cuda.Stream(device=device)

            # 预热并标定单向 D2H 基准耗时
            with torch.cuda.stream(store_stream):
                cpu_d2h.copy_(gpu_d2h, non_blocking=True)
            with torch.cuda.stream(load_stream):
                gpu_h2d.copy_(cpu_h2d, non_blocking=True)
            torch.cuda.synchronize(device)

            d2h_start = torch.cuda.Event(enable_timing=True)
            d2h_end = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(store_stream):
                d2h_start.record(store_stream)
                cpu_d2h.copy_(gpu_d2h, non_blocking=True)
                d2h_end.record(store_stream)
            d2h_end.synchronize()
            d2h_ms = d2h_start.elapsed_time(d2h_end)
            assert d2h_ms > 0.5

            # 再跑一步 execute_model（步尾在 output_copy_stream 上做 D2H），随后双 CE 满载
            # 下在 compute_stream 记录定时事件 + 3,072 B 元数据 H2D，确认零队头阻塞
            runner.execute_model(
                [
                    SeqInput(
                        batch_slot_idx=0,
                        token_ids=(out.next_tokens[0],),
                        start_pos=4,
                    )
                ],
                block_table_update=BlockTableUpdate(
                    new_blocks_by_batch_slot=((0, (2,)),)
                ),
            )

            prep_start = torch.cuda.Event(enable_timing=True)
            prep_end = torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            with torch.cuda.stream(store_stream):
                cpu_d2h.copy_(gpu_d2h, non_blocking=True)
            with torch.cuda.stream(load_stream):
                gpu_h2d.copy_(cpu_h2d, non_blocking=True)
            prep_start.record(compute_stream)
            meta_gpu.copy_(meta_cpu, non_blocking=True)
            prep_end.record(compute_stream)
            prep_end.synchronize()
            prep_wall_ms = (time.perf_counter() - t0) * 1000.0
            torch.cuda.synchronize(device)

            assert prep_wall_ms < d2h_ms * 0.5, (
                f"compute_stream 定时事件与 3 KiB H2D 疑被后台双流 DMA 阻塞："
                f"prep_wall_ms={prep_wall_ms:.2f} ms, d2h_ms={d2h_ms:.2f} ms"
            )
    finally:
        worker.close()
    assert worker.model_runner._output_copy_stream is None
