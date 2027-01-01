"""Phase 2 单元测试：data plane KV Connector、CpuPinnedBlockCache、批量拷贝与
Worker 单趟闭环（纯 CPU）。"""

from __future__ import annotations

import ast
from dataclasses import dataclass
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
    KVConnectorOutput,
    LoadJobSpec,
    StoreJobSpec,
)
from mini_infra.model import ModelConfig
from mini_infra.worker import (
    BatchCopyBackend,
    BlockTableUpdate,
    CpuPinnedBlockCache,
    CuMemcpyBatchCopyBackend,
    KVCachePoolSpecs,
    KVConnectorWorker,
    OffloadingConnectorWorker,
    OffloadingHandler,
    PagedBlockCache,
    SeqInput,
    TritonBatchCopyBackend,
    Worker,
    available_batch_copy_backends,
    coalesce_block_pairs,
    create_batch_copy_backend,
)
from mini_infra.worker.kv_connector.cpu_gpu_handler import _InflightTransfer

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "mini_infra"


def _make_offload_engine_config(
    *, block_size: int = 4, num_cpu_blocks: int = 8
) -> EngineConfig:
    return EngineConfig(
        kv_cache_config=PagedCacheConfig(
            block_size=block_size, is_prefix_caching_enabled=True
        ),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(batching_policy=RaggedBatchConfig(16)),
        kv_offloading_config=KVOffloadingConfig(num_cpu_blocks=num_cpu_blocks),
    )


def _make_baseline_engine_config(*, block_size: int = 4) -> EngineConfig:
    return EngineConfig(
        kv_cache_config=PagedCacheConfig(
            block_size=block_size, is_prefix_caching_enabled=True
        ),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(batching_policy=RaggedBatchConfig(16)),
    )


def test_coalesce_block_pairs() -> None:
    assert coalesce_block_pairs((), ()) == ()
    assert coalesce_block_pairs((3,), (7,)) == ((3, 7, 1),)
    # 仅当源与目标同步 +1 递增时才合并
    assert coalesce_block_pairs(
        (4, 5, 6, 1, 2, 9, 10),
        (10, 11, 12, 0, 1, 5, 7),
    ) == (
        (4, 10, 3),
        (1, 0, 2),
        (9, 5, 1),
        (10, 7, 1),
    )
    # 逆序块号不可合并
    assert coalesce_block_pairs((3, 2, 1), (3, 2, 1)) == (
        (3, 3, 1),
        (2, 2, 1),
        (1, 1, 1),
    )
    with pytest.raises(ValueError, match="长度必须一致"):
        coalesce_block_pairs((1, 2), (1,))


def test_cpu_pinned_block_cache_layout_and_validation() -> None:
    cache = CpuPinnedBlockCache(
        num_layers=2,
        num_cpu_blocks=6,
        block_size=4,
        num_kv_heads=2,
        head_dim=8,
        dtype=torch.float32,
        is_pinned=False,
    )
    assert cache.is_pinned is False
    assert cache.spec.num_layers == 2
    assert cache.spec.num_blocks == 6
    assert cache.spec.block_size == 4
    assert cache.bytes_per_block == 2 * 2 * 4 * 2 * 8 * 4
    assert cache.total_bytes == 6 * cache.bytes_per_block
    for key_pool, value_pool in cache.kv_pools:
        assert key_pool.shape == (6, 4, 2, 8)
        assert value_pool.shape == (6, 4, 2, 8)
        assert key_pool.device.type == "cpu"
        assert key_pool.is_contiguous() and value_pool.is_contiguous()
        assert not key_pool.any() and not value_pool.any()

    with pytest.raises(ValueError, match="num_cpu_blocks"):
        CpuPinnedBlockCache(2, 0, 4, 2, 8, torch.float32)


def test_lbnhc_two_tier_store_overwrite_load_bit_exact_cpu() -> None:
    torch.manual_seed(42)
    gpu_cache = PagedBlockCache(
        num_layers=3,
        num_blocks=8,
        block_size=4,
        num_kv_heads=2,
        head_dim=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    # 写入源 GPU 块（跳过 block 0 null block），包含连续段与零散块
    src_gpu_blocks = (1, 2, 5, 6)
    dst_cpu_blocks = (0, 1, 4, 2)  # (1,2)->(0,1) 可合并，(5)->(4) 与 (6)->(2) 拆开
    reload_gpu_blocks = (3, 4, 7, 1)
    originals: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer_idx in range(3):
        key_pool, val_pool = gpu_cache.kv_pools[layer_idx]
        key_pool[1:].normal_()
        val_pool[1:].normal_()
        originals.append((key_pool.clone(), val_pool.clone()))

    connector = OffloadingConnectorWorker(gpu_cache, num_cpu_blocks=6)
    assert connector.is_cpu_pinned is False
    assert connector.transfer_backend == "torch_copy"
    assert connector.cpu_pool_spec.num_blocks == 6

    # 1. D2H Store: GPU -> CPU
    store_meta = KVConnectorMetadata(
        store_jobs=(
            StoreJobSpec(
                job_id=1,
                gpu_block_ids=src_gpu_blocks,
                cpu_block_ids=dst_cpu_blocks,
            ),
        )
    )
    connector.bind_connector_metadata(store_meta)
    connector.start_save_kv()
    connector.clear_connector_metadata()
    store_out = connector.get_finished()
    assert store_out.finished_store_job_ids == (1,)
    assert store_out.finished_load_job_ids == ()
    assert store_out.stored_blocks == len(src_gpu_blocks)
    assert store_out.store_transfer_ms >= 0.0

    # 校验 CPU offload pool 与原始 GPU 块逐位一致
    assert connector._cpu_cache is not None
    for layer_idx in range(3):
        orig_k, orig_v = originals[layer_idx]
        cpu_k, cpu_v = connector._cpu_cache.kv_pools[layer_idx]
        for gpu_id, cpu_id in zip(src_gpu_blocks, dst_cpu_blocks):
            assert torch.equal(cpu_k[cpu_id], orig_k[gpu_id])
            assert torch.equal(cpu_v[cpu_id], orig_v[gpu_id])

    # 2. 覆写 GPU 全部非 null 块为脏值，再 H2D Load 回不同物理块
    for layer_idx in range(3):
        key_pool, val_pool = gpu_cache.kv_pools[layer_idx]
        key_pool[1:].fill_(-999.0)
        val_pool[1:].fill_(-888.0)

    load_meta = KVConnectorMetadata(
        load_jobs=(
            LoadJobSpec(
                job_id=2,
                cpu_block_ids=dst_cpu_blocks,
                gpu_block_ids=reload_gpu_blocks,
                is_async=False,
            ),
        )
    )
    connector.bind_connector_metadata(load_meta)
    connector.start_load_kv()
    connector.clear_connector_metadata()
    load_out = connector.get_finished()
    assert load_out.finished_load_job_ids == (2,)
    assert load_out.loaded_blocks == len(reload_gpu_blocks)

    for layer_idx in range(3):
        orig_k, orig_v = originals[layer_idx]
        gpu_k, gpu_v = gpu_cache.kv_pools[layer_idx]
        for orig_gpu_id, new_gpu_id in zip(src_gpu_blocks, reload_gpu_blocks):
            assert torch.equal(gpu_k[new_gpu_id], orig_k[orig_gpu_id])
            assert torch.equal(gpu_v[new_gpu_id], orig_v[orig_gpu_id])
        # 未加载的 block 0 (null block) 保持全零，未覆盖块保持哨兵值
        assert not gpu_k[0].any() and not gpu_v[0].any()
        assert torch.all(gpu_k[2] == -999.0) and torch.all(gpu_v[2] == -888.0)

    connector.close()
    connector.close()  # 幂等关闭

    # 几何不匹配须报错
    bad_cpu = CpuPinnedBlockCache(2, 4, 4, 2, 8, torch.float32)
    with pytest.raises(ValueError, match="块几何规格不一致"):
        create_batch_copy_backend(gpu_cache, bad_cpu)


@dataclass(frozen=True, slots=True)
class _ManualTransfer(_InflightTransfer):
    """测试专用不可变传输记录（用于直接验证 OffloadingHandler 模板骨架）。"""

    elapsed_ms: float = 1.0


class _ManualOffloadingHandler(OffloadingHandler[_ManualTransfer]):
    """测试专用 OffloadingHandler：按 job_id 显式控制完成时刻，零生产代码侵入。"""

    def __init__(
        self,
        copy_backend: BatchCopyBackend,
        *,
        submit_ms: float = 0.25,
        drain_wait_ms: float = 0.0,
    ) -> None:
        super().__init__(copy_backend)
        self._ready_job_ids: set[int] = set()
        self._submit_ms = submit_ms
        self._drain_wait_ms = drain_wait_ms

    def mark_ready(self, job_id: int) -> None:
        self._ready_job_ids.add(job_id)

    def submit_load(
        self,
        job: LoadJobSpec,
        *,
        ready_event: torch.cuda.Event | None = None,
    ) -> None:
        del ready_event
        self._copy_backend.copy_blocks(
            job.cpu_block_ids, job.gpu_block_ids, is_h2d=True, stream=None
        )
        if not job.is_async:
            self._ready_job_ids.add(job.job_id)
        self._inflight_loads.append(
            _ManualTransfer(
                job_id=job.job_id,
                num_blocks=len(job.gpu_block_ids),
                is_async=job.is_async,
                submit_wall_ms=self._submit_ms,
            )
        )

    def submit_store(self, job: StoreJobSpec) -> None:
        self._copy_backend.copy_blocks(
            job.gpu_block_ids, job.cpu_block_ids, is_h2d=False, stream=None
        )
        self._inflight_stores.append(
            _ManualTransfer(
                job_id=job.job_id,
                num_blocks=len(job.gpu_block_ids),
                is_async=True,
                submit_wall_ms=self._submit_ms,
            )
        )

    def _is_transfer_ready(self, item: _ManualTransfer) -> bool:
        return item.job_id in self._ready_job_ids

    def _transfer_elapsed_ms(self, item: _ManualTransfer) -> float:
        return item.elapsed_ms

    def _wait_for_transfer(self, target: _ManualTransfer) -> None:
        self._ready_job_ids.add(target.job_id)

    def _wait_for_all_inflight(self) -> float:
        for queue in (self._inflight_loads, self._inflight_stores):
            for item in queue:
                self._ready_job_ids.add(item.job_id)
        return self._drain_wait_ms


class _GatedKVConnectorWorker(KVConnectorWorker):
    """测试专用 KVConnectorWorker 装饰器：透传真实张量拷贝，显式扣留与放行异步完成回报。

    - `sync_load`（`is_async=False`）恒当步直接放行；
    - `async_load` / `store` 被扣留直至调用 `release_load` / `release_store`、
      `get_finished(should_wait_if_idle=True)` 自动放行最早扣留作业，或调用
      `wait_for_all_transfers()` 排空。
    """

    def __init__(self, inner: KVConnectorWorker) -> None:
        self._inner = inner
        self._sync_load_ids: set[int] = set()
        self._blocks_by_load_id: dict[int, int] = {}
        self._blocks_by_store_id: dict[int, int] = {}
        self._held_loads: dict[int, int] = {}
        self._held_stores: dict[int, int] = {}
        self._released_loads: list[tuple[int, int]] = []
        self._released_stores: list[tuple[int, int]] = []

    @property
    def transfer_backend(self) -> str:
        return self._inner.transfer_backend

    @property
    def has_held_transfers(self) -> bool:
        return bool(
            self._held_loads
            or self._held_stores
            or self._released_loads
            or self._released_stores
        )

    def release_load(self, job_id: int) -> None:
        num_blocks = self._held_loads.pop(job_id)
        self._released_loads.append((job_id, num_blocks))

    def release_store(self, job_id: int) -> None:
        num_blocks = self._held_stores.pop(job_id)
        self._released_stores.append((job_id, num_blocks))

    def bind_connector_metadata(self, metadata: KVConnectorMetadata) -> None:
        for load_job in metadata.load_jobs:
            self._blocks_by_load_id[load_job.job_id] = len(load_job.gpu_block_ids)
            if not load_job.is_async:
                self._sync_load_ids.add(load_job.job_id)
        for store_job in metadata.store_jobs:
            self._blocks_by_store_id[store_job.job_id] = len(store_job.gpu_block_ids)
        self._inner.bind_connector_metadata(metadata)

    def clear_connector_metadata(self) -> None:
        self._inner.clear_connector_metadata()

    def start_load_kv(self, *, should_defer_async: bool = False) -> None:
        self._inner.start_load_kv(should_defer_async=should_defer_async)

    def flush_deferred_async_loads(self) -> None:
        self._inner.flush_deferred_async_loads()

    def start_save_kv(self) -> None:
        self._inner.start_save_kv()

    def _absorb_inner_output(
        self, inner_out: KVConnectorOutput
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        immediate_loads: list[tuple[int, int]] = []
        for job_id in inner_out.finished_load_job_ids:
            num_blocks = self._blocks_by_load_id.pop(job_id)
            if job_id in self._sync_load_ids:
                self._sync_load_ids.remove(job_id)
                immediate_loads.append((job_id, num_blocks))
            else:
                self._held_loads[job_id] = num_blocks
        for job_id in inner_out.finished_store_job_ids:
            num_blocks = self._blocks_by_store_id.pop(job_id)
            self._held_stores[job_id] = num_blocks
        return immediate_loads, []

    def get_finished(self, *, should_wait_if_idle: bool = False) -> KVConnectorOutput:
        inner_out = self._inner.get_finished(should_wait_if_idle=False)
        ready_loads, ready_stores = self._absorb_inner_output(inner_out)
        if self._released_loads:
            ready_loads.extend(self._released_loads)
            self._released_loads.clear()
        if self._released_stores:
            ready_stores.extend(self._released_stores)
            self._released_stores.clear()

        if (
            should_wait_if_idle
            and not ready_loads
            and not ready_stores
            and (self._held_loads or self._held_stores)
        ):
            load_head = next(iter(self._held_loads), None)
            store_head = next(iter(self._held_stores), None)
            if load_head is not None and (store_head is None or load_head <= store_head):
                ready_loads.append((load_head, self._held_loads.pop(load_head)))
            else:
                assert store_head is not None
                ready_stores.append((store_head, self._held_stores.pop(store_head)))

        return KVConnectorOutput(
            finished_load_job_ids=tuple(job_id for job_id, _ in ready_loads),
            finished_store_job_ids=tuple(job_id for job_id, _ in ready_stores),
            load_transfer_ms=inner_out.load_transfer_ms if ready_loads else 0.0,
            store_transfer_ms=inner_out.store_transfer_ms if ready_stores else 0.0,
            loaded_blocks=sum(n for _, n in ready_loads),
            stored_blocks=sum(n for _, n in ready_stores),
            wait_ms=inner_out.wait_ms,
            load_submit_ms=inner_out.load_submit_ms if ready_loads else 0.0,
            store_submit_ms=inner_out.store_submit_ms if ready_stores else 0.0,
        )

    def wait_for_all_transfers(self) -> KVConnectorOutput:
        inner_out = self._inner.wait_for_all_transfers()
        ready_loads, ready_stores = self._absorb_inner_output(inner_out)
        ready_loads.extend(self._released_loads)
        self._released_loads.clear()
        ready_loads.extend(self._held_loads.items())
        self._held_loads.clear()
        ready_stores.extend(self._released_stores)
        self._released_stores.clear()
        ready_stores.extend(self._held_stores.items())
        self._held_stores.clear()
        return KVConnectorOutput(
            finished_load_job_ids=tuple(job_id for job_id, _ in ready_loads),
            finished_store_job_ids=tuple(job_id for job_id, _ in ready_stores),
            load_transfer_ms=inner_out.load_transfer_ms,
            store_transfer_ms=inner_out.store_transfer_ms,
            loaded_blocks=sum(n for _, n in ready_loads),
            stored_blocks=sum(n for _, n in ready_stores),
            wait_ms=inner_out.wait_ms,
            load_submit_ms=inner_out.load_submit_ms,
            store_submit_ms=inner_out.store_submit_ms,
        )

    def close(self) -> None:
        self._held_loads.clear()
        self._held_stores.clear()
        self._released_loads.clear()
        self._released_stores.clear()
        self._inner.close()


def test_offloading_handler_fifo_idle_wait_and_drain() -> None:
    """通过测试侧 _ManualOffloadingHandler 验证 OffloadingHandler 模板的 FIFO 阻塞、
    sync_load 优先、0-token 空步等待与排空语义（生产代码零 Test-only 钩子）。"""
    gpu_cache = PagedBlockCache(
        num_layers=2,
        num_blocks=6,
        block_size=4,
        num_kv_heads=1,
        head_dim=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    cpu_cache = CpuPinnedBlockCache(2, 5, 4, 1, 8, torch.float32, is_pinned=False)
    backend = create_batch_copy_backend(gpu_cache, cpu_cache)
    handler = _ManualOffloadingHandler(
        backend,
        submit_ms=0.25,
        drain_wait_ms=3.5,
    )

    # 1. 队首 async_load (10) 未完成时，即使后续 async_load (11) 已就绪也须严守 FIFO；
    #    store (12) 跑在独立队列上互不阻塞。
    handler.submit_load(
        LoadJobSpec(job_id=10, cpu_block_ids=(0,), gpu_block_ids=(1,), is_async=True)
    )
    handler.submit_load(
        LoadJobSpec(job_id=11, cpu_block_ids=(1,), gpu_block_ids=(2,), is_async=True)
    )
    handler.submit_store(
        StoreJobSpec(job_id=12, gpu_block_ids=(3, 4), cpu_block_ids=(2, 3))
    )

    handler.mark_ready(11)
    handler.mark_ready(12)
    out1 = handler.poll_finished(should_wait_if_idle=False)
    assert out1.finished_load_job_ids == ()
    assert out1.finished_store_job_ids == (12,)
    assert out1.stored_blocks == 2
    assert out1.load_submit_ms == 0.0
    assert out1.store_submit_ms == pytest.approx(0.25)
    assert out1.wait_ms == 0.0

    # 队首 (10) 就绪后，同队列已就绪的 (11) 一并按 FIFO 回收
    handler.mark_ready(10)
    out2 = handler.poll_finished(should_wait_if_idle=False)
    assert out2.finished_load_job_ids == (10, 11)
    assert out2.loaded_blocks == 2
    assert out2.load_submit_ms == pytest.approx(0.5)
    assert out2.store_submit_ms == 0.0
    assert handler.has_inflight_transfers is False

    # 2. 0-token 步 should_wait_if_idle=True 仅推进最早在途作业 (job_id 最小)，不空转
    handler.submit_load(
        LoadJobSpec(job_id=20, cpu_block_ids=(0,), gpu_block_ids=(1,), is_async=True)
    )
    handler.submit_store(StoreJobSpec(job_id=21, gpu_block_ids=(2,), cpu_block_ids=(4,)))
    out_idle_load = handler.poll_finished(should_wait_if_idle=True)
    assert out_idle_load.finished_load_job_ids == (20,)
    assert out_idle_load.finished_store_job_ids == ()
    assert out_idle_load.load_submit_ms == pytest.approx(0.25)
    assert out_idle_load.wait_ms >= 0.0
    assert handler.has_inflight_transfers is True

    # 仅剩 store (21) 时，0-token 步推进剩余 store
    out_idle_store = handler.poll_finished(should_wait_if_idle=True)
    assert out_idle_store.finished_load_job_ids == ()
    assert out_idle_store.finished_store_job_ids == (21,)
    assert out_idle_store.store_submit_ms == pytest.approx(0.25)
    assert out_idle_store.wait_ms >= 0.0
    assert handler.has_inflight_transfers is False

    # 3. wait_for_all 排空剩余全部在途作业并汇总总 wait_ms
    handler.submit_load(
        LoadJobSpec(job_id=30, cpu_block_ids=(0,), gpu_block_ids=(1,), is_async=True)
    )
    handler.submit_store(StoreJobSpec(job_id=31, gpu_block_ids=(2,), cpu_block_ids=(4,)))
    out_drain = handler.wait_for_all()
    assert out_drain.finished_load_job_ids == (30,)
    assert out_drain.finished_store_job_ids == (31,)
    assert out_drain.loaded_blocks == 1
    assert out_drain.stored_blocks == 1
    assert out_drain.load_submit_ms == pytest.approx(0.25)
    assert out_drain.store_submit_ms == pytest.approx(0.25)
    assert out_drain.wait_ms == pytest.approx(3.5)
    # 4. sync_load 当步完成时直接将 sync 阻塞时间计入 wait_ms，不污染 async_load
    handler.submit_load(
        LoadJobSpec(job_id=40, cpu_block_ids=(0,), gpu_block_ids=(1,), is_async=False)
    )
    out_sync = handler.poll_finished(should_wait_if_idle=False)
    assert out_sync.finished_load_job_ids == (40,)
    assert out_sync.load_transfer_ms == pytest.approx(1.0)
    assert out_sync.wait_ms == pytest.approx(1.0)
    assert handler.has_inflight_transfers is False
    handler.close()


def test_gated_kv_connector_sync_priority_and_explicit_release() -> None:
    """验证 OffloadingConnectorWorker 的 sync_load 优先发射，以及测试侧装饰器对异步
    完成与乱序放行的确定性控制。"""
    gpu_cache = PagedBlockCache(
        num_layers=2,
        num_blocks=6,
        block_size=4,
        num_kv_heads=1,
        head_dim=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    inner = OffloadingConnectorWorker(gpu_cache, num_cpu_blocks=5)
    gated = _GatedKVConnectorWorker(inner)

    # 同一步混排 async_load (10) + sync_load (11) + store (12)：
    # sync_load (11) 立即回报，async_load (10) 与 store (12) 被门控扣留。
    meta = KVConnectorMetadata(
        load_jobs=(
            LoadJobSpec(job_id=10, cpu_block_ids=(0,), gpu_block_ids=(1,), is_async=True),
            LoadJobSpec(
                job_id=11, cpu_block_ids=(1,), gpu_block_ids=(2,), is_async=False
            ),
        ),
        store_jobs=(StoreJobSpec(job_id=12, gpu_block_ids=(3, 4), cpu_block_ids=(2, 3)),),
    )
    gated.bind_connector_metadata(meta)
    gated.start_load_kv()
    gated.start_save_kv()
    gated.clear_connector_metadata()

    out1 = gated.get_finished(should_wait_if_idle=False)
    assert out1.finished_load_job_ids == (11,)
    assert out1.finished_store_job_ids == ()
    assert out1.loaded_blocks == 1
    assert gated.has_held_transfers is True

    # 显式先放行 store (12)（乱序完成），async_load (10) 仍挂起
    gated.release_store(12)
    out2 = gated.get_finished(should_wait_if_idle=False)
    assert out2.finished_load_job_ids == ()
    assert out2.finished_store_job_ids == (12,)
    assert out2.stored_blocks == 2

    # 再显式放行 async_load (10)
    gated.release_load(10)
    out3 = gated.get_finished(should_wait_if_idle=False)
    assert out3.finished_load_job_ids == (10,)
    assert out3.loaded_blocks == 1
    assert gated.has_held_transfers is False
    gated.close()


def test_worker_single_round_trip_with_kv_connector_and_zero_token_step(
    diverse_model_config: ModelConfig,
) -> None:
    block_size = 4
    prompt = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]  # 2 个满块 (8 tokens) + 2 个后缀 token

    # 1. 基线 Worker：连续执行整段 Prompt Prefill，捕获参考首 Token Logits
    baseline_worker = Worker(
        _make_baseline_engine_config(block_size=block_size),
        diverse_model_config,
        "cpu",
    )
    try:
        baseline_worker.initialize_input_batch(4, max_num_reqs=2, max_num_tokens=16)
        base_specs = baseline_worker.initialize_kv_cache(num_blocks=8)
        assert isinstance(base_specs, KVCachePoolSpecs)
        assert base_specs.cpu_offload is None
        assert base_specs.cpu_offload_total_bytes == 0
        assert base_specs.offload_transfer_backend is None
        assert baseline_worker.has_kv_connector is False
        assert baseline_worker.drain_kv_transfers() is None

        base_out = baseline_worker.execute_model(
            [SeqInput(batch_slot_idx=0, token_ids=prompt, start_pos=0)],
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=((0, (1, 2, 3)),)
            ),
            should_capture_logits=True,
        )
        assert base_out.kv_connector_output is None
        assert base_out.captured_logits is not None
        expected_logits = base_out.captured_logits.clone()
        expected_next_tokens = list(base_out.next_tokens)
    finally:
        baseline_worker.close()

    # 2. 启用 KVOffloadingConfig 的 Worker：
    # 单步 Prefill+Store -> 破坏 GPU -> 单步 sync_load+后缀前向
    worker = Worker(
        _make_offload_engine_config(block_size=block_size, num_cpu_blocks=6),
        diverse_model_config,
        "cpu",
    )
    try:
        worker.initialize_input_batch(4, max_num_reqs=2, max_num_tokens=16)
        specs = worker.initialize_kv_cache(num_blocks=8)
        assert worker.has_kv_connector is True
        assert specs.cpu_offload is not None
        assert specs.cpu_offload.num_blocks == 6
        assert specs.is_cpu_pinned is False
        assert specs.offload_transfer_backend == "torch_copy"
        # GPU total_bytes 严禁混入 Host cpu offload pool 字节数
        assert specs.total_bytes == specs.target.total_bytes
        assert specs.total_bytes_per_block == specs.target.bytes_per_block
        assert specs.cpu_offload_total_bytes == specs.cpu_offload.total_bytes

        # Step 1: 计算前 8 个 Token（2 满块）并在单次 execute_model 中 Store 至 CPU (0, 1)
        step1_out = worker.execute_model(
            [
                SeqInput(
                    batch_slot_idx=0,
                    token_ids=prompt[:8],
                    start_pos=0,
                    num_sampled_tokens=0,
                )
            ],
            block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=((0, (1, 2)),)),
            kv_connector_metadata=KVConnectorMetadata(
                store_jobs=(
                    StoreJobSpec(job_id=1, gpu_block_ids=(1, 2), cpu_block_ids=(0, 1)),
                )
            ),
        )
        assert step1_out.kv_connector_output is not None
        assert step1_out.kv_connector_output.finished_store_job_ids == (1,)
        assert step1_out.kv_connector_output.stored_blocks == 2

        # 破坏全部 GPU 物理块，模拟 L1 被彻底挤出覆写
        for key_pool, val_pool in worker.model_runner._require_block_cache().kv_pools:
            key_pool[1:].fill_(12345.0)
            val_pool[1:].fill_(-12345.0)

        # Step 2: 在 batch_slot_idx=1 与新 GPU 块 (4, 5, 6) 上单趟 sync_load + 后缀前向
        step2_out = worker.execute_model(
            [
                SeqInput(
                    batch_slot_idx=1,
                    token_ids=prompt[8:],
                    start_pos=8,
                    num_sampled_tokens=1,
                )
            ],
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=((1, (4, 5, 6)),),
                retired_batch_slots=(0,),
            ),
            should_capture_logits=True,
            kv_connector_metadata=KVConnectorMetadata(
                load_jobs=(
                    LoadJobSpec(
                        job_id=2,
                        cpu_block_ids=(0, 1),
                        gpu_block_ids=(4, 5),
                        is_async=False,
                    ),
                )
            ),
        )
        assert step2_out.kv_connector_output is not None
        assert step2_out.kv_connector_output.finished_load_job_ids == (2,)
        assert step2_out.kv_connector_output.loaded_blocks == 2
        assert step2_out.captured_logits is not None
        assert step2_out.next_tokens == expected_next_tokens
        torch.testing.assert_close(
            step2_out.captured_logits, expected_logits, atol=1e-4, rtol=0
        )

        # Step 3: 经测试侧 _GatedKVConnectorWorker 验证 0-token 纯传输等待步 +
        # retired_batch_slots 清理不丢弃 diff
        assert isinstance(worker.kv_connector, OffloadingConnectorWorker)
        worker.kv_connector = _GatedKVConnectorWorker(worker.kv_connector)
        step3_out = worker.execute_model(
            (),
            block_table_update=BlockTableUpdate(retired_batch_slots=(1,)),
            kv_connector_metadata=KVConnectorMetadata(
                load_jobs=(
                    LoadJobSpec(
                        job_id=3,
                        cpu_block_ids=(0,),
                        gpu_block_ids=(7,),
                        is_async=True,
                    ),
                )
            ),
        )
        assert step3_out.next_tokens == []
        assert step3_out.model_ms == 0.0
        assert step3_out.prepare_ms == 0.0
        assert step3_out.kv_connector_output is not None
        assert step3_out.kv_connector_output.finished_load_job_ids == (3,)
        assert step3_out.kv_connector_output.loaded_blocks == 1
        # 确认 0-token 步同步清理了 batch_slot_idx=1 的常驻块表
        assert worker.model_runner.input_batch._blocks_by_batch_slot[1] == []

        drain_out = worker.drain_kv_transfers()
        assert drain_out == KVConnectorOutput()
    finally:
        worker.close()
        worker.close()  # 幂等关闭


def test_worker_kv_connector_static_isolation_and_no_request_idx() -> None:
    """非 Worker 运行时层严禁触碰 CpuPinnedBlockCache；worker/kv_connector/ 严禁感知
    request_idx。"""
    non_worker_runtime_dirs = (
        "config",
        "inputs",
        "model",
        "core",
        "engine",
        "entrypoints",
        "profiling",
    )
    forbidden_attrs = frozenset({"_cpu_cache", "cpu_cache"})
    violations: list[str] = []
    for dirname in non_worker_runtime_dirs:
        for py_path in sorted((SRC_ROOT / dirname).rglob("*.py")):
            rel = py_path.relative_to(SRC_ROOT)
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and any(
                    alias.name == "CpuPinnedBlockCache" for alias in node.names
                ):
                    violations.append(f"{rel}:{node.lineno} imports CpuPinnedBlockCache")
                elif isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                    violations.append(f"{rel}:{node.lineno} accesses .{node.attr}")

    for py_path in sorted((SRC_ROOT / "worker" / "kv_connector").rglob("*.py")):
        rel = py_path.relative_to(SRC_ROOT)
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "request_idx":
                violations.append(f"{rel}:{node.lineno} references request_idx")
            elif isinstance(node, ast.arg) and node.arg == "request_idx":
                violations.append(f"{rel}:{node.lineno} defines arg request_idx")
            elif isinstance(node, ast.Attribute) and node.attr == "request_idx":
                violations.append(f"{rel}:{node.lineno} accesses .request_idx")

    assert not violations, "KV Connector 数据面隔离违例:\n  " + "\n  ".join(violations)


def test_available_batch_copy_backends_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 available_batch_copy_backends 按设备类型、驱动支持与 is_pinned 返回唯一优先
    级。"""
    assert available_batch_copy_backends("cpu") == ("torch_copy",)
    assert available_batch_copy_backends(torch.device("cpu"), is_pinned=False) == (
        "torch_copy",
    )

    cuda_dev = torch.device("cuda", 0)
    monkeypatch.setattr(
        CuMemcpyBatchCopyBackend, "is_available", classmethod(lambda _: True)
    )
    monkeypatch.setattr(
        TritonBatchCopyBackend, "is_available", classmethod(lambda _: True)
    )
    assert available_batch_copy_backends(cuda_dev, is_pinned=True) == (
        "cu_memcpy_batch",
        "triton_batch",
        "torch_copy",
    )
    assert available_batch_copy_backends(cuda_dev, is_pinned=False) == (
        "cu_memcpy_batch",
        "torch_copy",
    )

    monkeypatch.setattr(
        CuMemcpyBatchCopyBackend, "is_available", classmethod(lambda _: False)
    )
    assert available_batch_copy_backends(cuda_dev, is_pinned=True) == (
        "triton_batch",
        "torch_copy",
    )
    assert available_batch_copy_backends(cuda_dev, is_pinned=False) == ("torch_copy",)

    monkeypatch.setattr(
        TritonBatchCopyBackend, "is_available", classmethod(lambda _: False)
    )
    assert available_batch_copy_backends(cuda_dev, is_pinned=True) == ("torch_copy",)


def test_worker_schedules_deferred_async_load_by_step_mode(
    diverse_model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证非空前向步按本步执行模式（Eager vs CUDA Graph）分流延后发射 async_load：
    - Eager 步（NONE）：sync_load -> prepare_step -> async_load -> forward -> store；
    - CUDA Graph 步（FULL_DECODE）：sync_load -> prepare_step -> replay -> async_load
      -> store；
    - 0-token 纯传输等待步：不延后，直接发射 async_load。"""
    worker = Worker(
        _make_offload_engine_config(block_size=4, num_cpu_blocks=6),
        diverse_model_config,
        "cpu",
    )
    try:
        worker.initialize_input_batch(4, max_num_reqs=2, max_num_tokens=16)
        worker.initialize_kv_cache(num_blocks=8)
        assert isinstance(worker.kv_connector, OffloadingConnectorWorker)
        handler = worker.kv_connector._require_handler()

        events: list[str] = []
        orig_submit_load = handler.submit_load
        orig_submit_store = handler.submit_store
        orig_prepare_step = worker.model_runner.input_batch.prepare_step
        orig_run_backbone = worker.model_runner._run_backbone

        def traced_submit_load(
            job: LoadJobSpec, *, ready_event: torch.cuda.Event | None = None
        ) -> None:
            kind = "async_load" if job.is_async else "sync_load"
            events.append(f"{kind}:{job.job_id}")
            orig_submit_load(job, ready_event=ready_event)

        def traced_submit_store(job: StoreJobSpec) -> None:
            events.append(f"store:{job.job_id}")
            orig_submit_store(job)

        def traced_prepare_step(*args, **kwargs):
            events.append("prepare_step")
            return orig_prepare_step(*args, **kwargs)

        def traced_run_backbone(*args, **kwargs):
            events.append("forward")
            return orig_run_backbone(*args, **kwargs)

        monkeypatch.setattr(handler, "submit_load", traced_submit_load)
        monkeypatch.setattr(handler, "submit_store", traced_submit_store)
        monkeypatch.setattr(
            worker.model_runner.input_batch, "prepare_step", traced_prepare_step
        )
        monkeypatch.setattr(worker.model_runner, "_run_backbone", traced_run_backbone)

        # 1. Eager 步：sync_load(1) -> prepare_step -> async_load(2) -> forward
        #    -> store(3)
        out = worker.execute_model(
            [SeqInput(batch_slot_idx=0, token_ids=(1, 2, 3, 4), start_pos=0)],
            block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=((0, (1,)),)),
            kv_connector_metadata=KVConnectorMetadata(
                load_jobs=(
                    LoadJobSpec(
                        job_id=2, cpu_block_ids=(0,), gpu_block_ids=(3,), is_async=True
                    ),
                    LoadJobSpec(
                        job_id=1, cpu_block_ids=(1,), gpu_block_ids=(2,), is_async=False
                    ),
                ),
                store_jobs=(
                    StoreJobSpec(job_id=3, gpu_block_ids=(1,), cpu_block_ids=(2,)),
                ),
            ),
        )
        assert events == [
            "sync_load:1",
            "prepare_step",
            "async_load:2",
            "forward",
            "store:3",
        ]
        assert out.kv_connector_output is not None
        assert out.kv_connector_output.finished_load_job_ids == (1, 2)
        assert out.kv_connector_output.finished_store_job_ids == (3,)

        # 2. CUDA Graph 步：sync_load(5) -> prepare_step -> replay -> async_load(6)
        #    -> store(7)
        events.clear()

        class _FakeFullGraphWrapper:
            def replay(self, padded_num_seqs: int) -> torch.Tensor:
                events.append("replay")
                return torch.zeros(
                    (padded_num_seqs, diverse_model_config.arch_config.hidden_size)
                )

        dispatcher = worker.model_runner._require_cudagraph_dispatcher()
        monkeypatch.setattr(
            dispatcher,
            "dispatch_seq_inputs",
            lambda _seq_inputs: (CudaGraphMode.FULL_DECODE, 1),
        )
        monkeypatch.setattr(
            worker.model_runner,
            "_require_full_cudagraph_wrapper",
            lambda: _FakeFullGraphWrapper(),
        )
        cg_out = worker.execute_model(
            [SeqInput(batch_slot_idx=0, token_ids=(5,), start_pos=4)],
            block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=((0, (5,)),)),
            kv_connector_metadata=KVConnectorMetadata(
                load_jobs=(
                    LoadJobSpec(
                        job_id=6, cpu_block_ids=(0,), gpu_block_ids=(4,), is_async=True
                    ),
                    LoadJobSpec(
                        job_id=5, cpu_block_ids=(1,), gpu_block_ids=(6,), is_async=False
                    ),
                ),
                store_jobs=(
                    StoreJobSpec(job_id=7, gpu_block_ids=(1,), cpu_block_ids=(3,)),
                ),
            ),
        )
        assert events == [
            "sync_load:5",
            "prepare_step",
            "replay",
            "async_load:6",
            "store:7",
        ]
        assert cg_out.kv_connector_output is not None
        assert cg_out.kv_connector_output.finished_load_job_ids == (5, 6)
        assert cg_out.kv_connector_output.finished_store_job_ids == (7,)

        # 3. 0-token 步不延后 async_load，直接发射并回报完成
        events.clear()
        zero_out = worker.execute_model(
            (),
            kv_connector_metadata=KVConnectorMetadata(
                load_jobs=(
                    LoadJobSpec(
                        job_id=4, cpu_block_ids=(0,), gpu_block_ids=(7,), is_async=True
                    ),
                ),
            ),
        )
        assert events == ["async_load:4"]
        assert zero_out.kv_connector_output is not None
        assert zero_out.kv_connector_output.finished_load_job_ids == (4,)
    finally:
        worker.close()
