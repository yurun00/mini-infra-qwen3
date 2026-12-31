"""Phase 1 纯 CPU Control Plane（KVOffloading）全覆盖单元测试。

覆盖：
- kv_transfer 线协议不可变结构校验；
- LRUOffloadingManager 状态机（FREE -> STORING -> READY <-> LOADING）、并发命中、
  LRU 淘汰序、全 pin 非致命背压跳过与 reset_stats / reset_prefix_cache 语义；
- KVCacheManager 统一 allocate_slots（sync_load / async_load 延迟登记）、pin_blocks /
  unpin_blocks 与 record_block_utilization 准确性；
- OffloadingConnectorScheduler + IterationScheduler 全链路：
  - sync_load 快路径（空闲 GPU / 命中块数 <= sync_load_max_blocks）；
  - async_load 重叠路径（WAITING_FOR_REMOTE_KVS、并发重叠、零重复计数）；
  - delay_free_blocks 与 has_pending_block_frees 防虚假 recompute 抢占与防虚假单请求 OOM；
  - 在途 D2H 期间抢占保护 + 抢占后经 CPU L2 恢复前缀；
  - 同步去重 store、多并发 async_load 死锁防线与极端小池远程块回收。
"""

import pytest

from mini_infra.config import (
    BatchingMethod,
    EngineConfig,
    KVOffloadingConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
)
from mini_infra.core import (
    IterationScheduler,
    KVCacheManager,
    KVConnectorMetadata,
    KVConnectorOutput,
    LoadJobSpec,
    LRUOffloadingManager,
    OffloadingConnectorScheduler,
    Request,
    RequestState,
    RequestStatus,
    SchedulePhase,
    StoreJobSpec,
    hash_block_tokens,
)


def _make_offloading_scheduler(
    *,
    block_size: int = 4,
    num_blocks: int = 16,
    max_running_requests: int = 4,
    token_budget: int = 64,
    num_cpu_blocks: int = 16,
    sync_load_max_blocks: int = 0,
) -> IterationScheduler:
    engine_config = EngineConfig(
        kv_cache_config=PagedCacheConfig(
            block_size=block_size,
            num_blocks=num_blocks,
            is_prefix_caching_enabled=True,
        ),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=max_running_requests,
            batching_policy=RaggedBatchConfig(token_budget),
        ),
        kv_offloading_config=KVOffloadingConfig(
            num_cpu_blocks=num_cpu_blocks,
            sync_load_max_blocks=sync_load_max_blocks,
        ),
    )
    return IterationScheduler(engine_config, max_running_requests, num_blocks)


def _sampled_for(output, next_token_id: int = 999) -> list[tuple[int, ...]]:
    return [(next_token_id,) for item in output.scheduled_items if item.should_sample]


def _make_chain_hashes(tokens: tuple[int, ...], block_size: int) -> tuple:
    hashes = []
    parent = None
    for start in range(0, len(tokens) - (len(tokens) % block_size), block_size):
        parent = hash_block_tokens(parent, tokens[start : start + block_size])
        hashes.append(parent)
    return tuple(hashes)


# ---------------------------------------------------------------------------
# 1. Wire protocol validation
# ---------------------------------------------------------------------------


def test_kv_transfer_wire_protocol_validation() -> None:
    load = LoadJobSpec(
        job_id=1, cpu_block_ids=(0, 1), gpu_block_ids=(3, 4), is_async=True
    )
    store = StoreJobSpec(job_id=2, gpu_block_ids=(3,), cpu_block_ids=(0,))
    meta = KVConnectorMetadata(load_jobs=(load,), store_jobs=(store,))
    assert not meta.is_empty
    assert KVConnectorMetadata().is_empty

    empty_out = KVConnectorOutput()
    assert not empty_out.has_finished_jobs
    done_out = KVConnectorOutput(finished_load_job_ids=(1,), finished_store_job_ids=(2,))
    assert done_out.has_finished_jobs

    with pytest.raises(ValueError, match="不能为空"):
        LoadJobSpec(job_id=1, cpu_block_ids=(), gpu_block_ids=(), is_async=False)
    with pytest.raises(ValueError, match="长度必须一致"):
        LoadJobSpec(job_id=1, cpu_block_ids=(0, 1), gpu_block_ids=(3,), is_async=False)
    with pytest.raises(ValueError, match="不能为空"):
        StoreJobSpec(job_id=2, gpu_block_ids=(), cpu_block_ids=())
    with pytest.raises(ValueError, match="长度必须一致"):
        StoreJobSpec(job_id=2, gpu_block_ids=(3,), cpu_block_ids=(0, 1))


# ---------------------------------------------------------------------------
# 2. LRUOffloadingManager state machine, LRU order & backpressure
# ---------------------------------------------------------------------------


def test_lru_offloading_manager_state_machine_concurrent_load_and_eviction() -> None:
    mgr = LRUOffloadingManager(num_cpu_blocks=3)
    h0, h1, h2, h3 = _make_chain_hashes(tuple(range(16)), block_size=4)

    # 1. FREE -> STORING：在途 STORING 不可被 lookup 命中，且同 hash 去重
    prepared_01 = mgr.prepare_store((h0, h1))
    assert [(h, bid) for h, bid in prepared_01] == [(h0, 0), (h1, 1)]
    assert mgr.num_used_blocks == 2
    assert mgr.num_ready_blocks == 0
    assert mgr.num_pinned_blocks == 2
    assert mgr.lookup((h0, h1)) == 0
    assert mgr.prepare_store((h0, h1)) == ()  # 在途去重，不跳过也不重复分配
    assert mgr.stats.num_skipped_store_blocks == 0

    # 2. STORING -> READY：完成后可按前缀连续命中
    mgr.complete_store((h0, h1), (0, 1))
    assert mgr.num_ready_blocks == 2
    assert mgr.num_pinned_blocks == 0
    assert mgr.stats.num_stored_blocks == 2
    assert mgr.lookup((h0, h1, h2)) == 2

    # 3. READY -> LOADING（并发双加载 ref_cnt == 2）：允许并发命中，且加载中不可淘汰
    load_a = mgr.prepare_load((h0,))
    load_b = mgr.prepare_load((h0,))
    assert load_a == (0,)
    assert load_b == (0,)
    assert mgr.num_pinned_blocks == 1
    assert mgr.lookup((h0, h1)) == 2

    # 填满第 3 块并完成（此时 0=LOADING(pin), 1=READY(LRU头), 2=READY(LRU尾)）
    prepared_2 = mgr.prepare_store((h2,))
    assert prepared_2 == ((h2, 2),)
    mgr.complete_store((h2,), (2,))
    assert mgr.num_used_blocks == 3
    assert mgr.stats.peak_used_cpu_blocks == 3

    # 淘汰只能淘汰 unpinned LRU 队首（块 1 = h1），绝不淘汰仍在 LOADING 中的块 0（h0）
    prepared_3 = mgr.prepare_store((h3,))
    assert prepared_3 == ((h3, 1),)
    assert mgr.stats.num_evicted_cpu_blocks == 1
    assert mgr.lookup((h0,)) == 1
    assert mgr.lookup((h0, h1)) == 1  # h1 已被淘汰
    mgr.complete_store((h3,), (1,))

    # 第一次 complete_load(0)：ref_cnt 2 -> 1，仍保持 LOADING
    mgr.complete_load(load_a)
    assert mgr.num_pinned_blocks == 1
    # 第二次 complete_load(0)：ref_cnt 1 -> 0，回到 READY 且置于 LRU 尾部（MRU）
    mgr.complete_load(load_b)
    assert mgr.num_pinned_blocks == 0
    assert mgr.stats.num_loaded_blocks == 2

    # 此时 LRU 次序应为：2(h2) 最旧 -> 1(h3) -> 0(h0) 最新
    h4 = hash_block_tokens(None, (100, 101, 102, 103))
    prepared_4 = mgr.prepare_store((h4,))
    assert prepared_4 == ((h4, 2),)  # 精准淘汰最旧的 h2，保留刚刷新到 MRU 的 h0
    mgr.complete_store((h4,), (2,))
    assert mgr.lookup((h0,)) == 1
    assert mgr.lookup((h4,)) == 1


def test_lru_offloading_manager_full_pin_backpressure_and_reset() -> None:
    mgr = LRUOffloadingManager(num_cpu_blocks=2)
    h0 = hash_block_tokens(None, (1, 2, 3, 4))
    h1 = hash_block_tokens(None, (5, 6, 7, 8))
    h2 = hash_block_tokens(None, (9, 10, 11, 12))

    # 全池均处于 STORING pin 保护时，新 store 非致命跳过
    prepared = mgr.prepare_store((h0, h1))
    assert len(prepared) == 2
    assert mgr.prepare_store((h2,)) == ()
    assert mgr.stats.num_skipped_store_blocks == 1

    with pytest.raises(RuntimeError, match="pin 保护块"):
        mgr.reset_stats()
    with pytest.raises(RuntimeError, match="pin 保护块"):
        mgr.reset_prefix_cache()

    mgr.complete_store((h0, h1), (0, 1))
    assert mgr.num_ready_blocks == 2

    # reset_stats 保留热缓存，仅清零运行计数并保留当前占用作为初始峰值
    mgr.reset_stats()
    assert mgr.num_ready_blocks == 2
    assert mgr.lookup((h0,)) == 1
    assert mgr.stats.num_stored_blocks == 0
    assert mgr.stats.num_skipped_store_blocks == 0
    assert mgr.stats.peak_used_cpu_blocks == 2

    # reset_prefix_cache 仅清空 L2 缓存索引与块绑定（不越界清统计）
    mgr.reset_prefix_cache()
    assert mgr.num_ready_blocks == 0
    assert mgr.num_used_blocks == 0
    assert mgr.lookup((h0,)) == 0
    assert mgr.stats.peak_used_cpu_blocks == 2

    # 清缓存后再 reset_stats 复现冷启动统计基线
    mgr.reset_stats()
    assert mgr.stats.peak_used_cpu_blocks == 0


# ---------------------------------------------------------------------------
# 3. KVCacheManager unified allocate_slots, delay_cache_blocks & pin_blocks
# ---------------------------------------------------------------------------


def test_kv_cache_manager_unified_allocate_slots_sync_and_async_delay_cache() -> None:
    mgr = KVCacheManager(block_size=4, num_blocks=10, is_prefix_caching_enabled=True)
    prompt = tuple(range(13))  # 3 full blocks (12 tokens) + 1 suffix token
    state_a = RequestState(Request(0, prompt, max_new_tokens=4))
    state_b = RequestState(Request(1, prompt, max_new_tokens=4))

    # async_load：先分配外部 2 满块（8 Token），should_delay_cache_blocks=True
    allocated = mgr.allocate_slots(
        0,
        0,
        local_computed_blocks=mgr.get_computed_blocks(state_a),
        num_external_computed_tokens=8,
        should_delay_cache_blocks=True,
    )
    assert allocated == (1, 2)
    assert mgr.block_table(0) == [1, 2]
    # H2D 完成前不得登记为 GPU cached block，其他请求严禁命中未写完的目标块
    assert mgr.block_pool.num_cached_blocks == 0
    assert mgr.get_computed_blocks(state_b).num_tokens == 0

    # 无 GPU L1 命中的 WAITING_FOR_REMOTE_KVS 请求仅含在途 H2D 目标块，不采样
    mgr.record_block_utilization()
    assert mgr.stats.block_utilization_samples == 0

    # H2D 完成后推进 cache_length 并调用 cache_blocks：提交延迟长度并登记 GPU L1
    state_a.cache_length = 8
    mgr.cache_blocks(state_a)
    assert mgr.block_pool.num_cached_blocks == 2
    assert mgr.get_computed_blocks(state_b).num_tokens == 8

    # 接着为后缀分配 5 Token（[8..13) -> 需第 3、4 块）
    suffix_blocks = mgr.allocate_slots(0, 5)
    assert suffix_blocks == (3, 4)
    assert mgr.block_table(0) == [1, 2, 3, 4]
    mgr.record_block_utilization()
    assert mgr.stats.block_utilization_samples == 1
    assert mgr.stats.mean_block_utilization == pytest.approx(13 / 16)

    # sync_load 快路径（should_delay_cache_blocks=False）：一次性覆盖外部块 + 后缀块
    state_c = RequestState(Request(2, tuple(range(100, 113)), max_new_tokens=2))
    sync_allocated = mgr.allocate_slots(
        2,
        1,
        local_computed_blocks=mgr.get_computed_blocks(state_c),
        num_external_computed_tokens=12,
        should_delay_cache_blocks=False,
    )
    assert sync_allocated == (5, 6, 7, 8)
    state_c.cache_length = 13
    mgr.cache_blocks(state_c)
    assert mgr.block_pool.num_cached_blocks == 5  # 2 (state_a) + 3 (state_c)

    # pin_blocks / unpin_blocks 保护源 GPU 块跨越 free 而不被归还至 free_block_queue
    mgr.pin_blocks((1, 2))
    mgr.free(0)
    assert mgr.block_pool.blocks[1].ref_cnt == 1
    assert mgr.block_pool.blocks[2].ref_cnt == 1
    assert mgr.block_pool.blocks[3].ref_cnt == 0
    mgr.unpin_blocks((1, 2))
    assert mgr.block_pool.blocks[1].ref_cnt == 0
    assert mgr.block_pool.blocks[2].ref_cnt == 0

    mgr.free(2)
    assert mgr.num_used_blocks == 0

    # 参数合法性校验
    with pytest.raises(ValueError, match="block_size 的整数倍"):
        mgr.allocate_slots(0, 0, num_external_computed_tokens=3)
    with pytest.raises(ValueError, match="should_delay_cache_blocks=True"):
        mgr.allocate_slots(
            0, 1, num_external_computed_tokens=4, should_delay_cache_blocks=True
        )


def test_record_block_utilization_keeps_gpu_prefix_and_excludes_pending_h2d_blocks() -> (
    None
):
    mgr = KVCacheManager(block_size=4, num_blocks=16, is_prefix_caching_enabled=True)
    # 预热 GPU L1 cached block（block 1 对应 tokens 0..3），随后释放为空闲 cached block
    warmup = RequestState(Request(0, (0, 1, 2, 3, 99), max_new_tokens=1))
    mgr.allocate_slots(0, 5, local_computed_blocks=mgr.get_computed_blocks(warmup))
    warmup.cache_length = 5
    mgr.cache_blocks(warmup)
    mgr.free(0)
    mgr.reset_stats()

    # req 1 命中 GPU L1 前 1 块（4 tokens），同时异步 H2D 预留后续 2 块（8 tokens）
    waiting_req = RequestState(Request(1, tuple(range(13)), max_new_tokens=2))
    computed = mgr.get_computed_blocks(waiting_req)
    assert computed.num_tokens == 4
    pending_blocks = mgr.allocate_slots(
        1,
        0,
        local_computed_blocks=computed,
        num_external_computed_tokens=8,
        should_delay_cache_blocks=True,
    )
    assert pending_blocks is not None and len(pending_blocks) == 2
    assert len(mgr.block_table(1)) == 3

    # 1. 仅存在该 WAITING_FOR_REMOTE_KVS 请求：保留已在 GPU 的 L1 满块（4/4 = 1.0），
    #    切去末尾 2 个在途 H2D 目标块
    mgr.record_block_utilization()
    assert mgr.stats.block_utilization_samples == 1
    assert mgr.stats.mean_block_utilization == pytest.approx(4 / 4)

    # 2. 并存独立 RUNNING 请求（占 1 块 1 token）：共 2 个已就绪块（8 槽），占 5 槽
    running_other = RequestState(Request(2, (50,), max_new_tokens=2))
    mgr.allocate_slots(2, 1, local_computed_blocks=mgr.get_computed_blocks(running_other))
    mgr.record_block_utilization()
    assert mgr.stats.block_utilization_samples == 2
    assert mgr.stats.mean_block_utilization == pytest.approx((1.0 + 5 / 8) / 2)

    # 3. 换入与 req 1 共享 L1 块的 RUNNING 请求（5 tokens -> 共享块 1 + 私有尾块）：
    #    已就绪 physical block 去重后仍为 2 块（8 槽），占 5 槽（不计在途 H2D 块）
    mgr.free(2)
    running_shared = RequestState(Request(3, (0, 1, 2, 3, 77), max_new_tokens=2))
    shared_computed = mgr.get_computed_blocks(running_shared)
    assert shared_computed.num_tokens == 4
    mgr.allocate_slots(3, 1, local_computed_blocks=shared_computed)
    mgr.record_block_utilization()
    assert mgr.stats.block_utilization_samples == 3
    assert mgr.stats.mean_block_utilization == pytest.approx((1.0 + 5 / 8 + 5 / 8) / 3)


# ---------------------------------------------------------------------------
# 4. IterationScheduler: sync_load fast path & sync_load_max_blocks threshold
# ---------------------------------------------------------------------------


def test_scheduler_sync_load_fast_path_on_idle_gpu_and_threshold() -> None:
    # 5 个物理块（含 null block -> 4 个可用 GPU 块），block_size=4
    scheduler = _make_offloading_scheduler(
        block_size=4,
        num_blocks=5,
        max_running_requests=2,
        token_budget=32,
        num_cpu_blocks=8,
        sync_load_max_blocks=0,
    )
    assert isinstance(scheduler.kv_connector, OffloadingConnectorScheduler)
    prefix = tuple(range(1, 9))  # 2 个满块（8 tokens）

    # Step 1：req 0 写入 2 个满块并卸载至 CPU L2，完成后释放 GPU 块
    req0 = RequestState(Request(0, (*prefix, 9), max_new_tokens=1))
    scheduler.add_requests([req0])
    out0 = scheduler.schedule(clock_ms=0.0)
    assert out0 is not None
    assert out0.kv_connector_metadata is not None
    assert len(out0.kv_connector_metadata.store_jobs) == 1
    store_job0 = out0.kv_connector_metadata.store_jobs[0]
    assert len(store_job0.gpu_block_ids) == 2
    # 模拟本步 D2H 完成回报
    finished0 = scheduler.commit_step(
        out0,
        _sampled_for(out0),
        clock_ms=1.0,
        kv_connector_output=KVConnectorOutput(
            finished_store_job_ids=(store_job0.job_id,)
        ),
    )
    assert [s.request.request_idx for s in finished0] == [0]
    assert scheduler.kv_cache_manager.num_used_blocks == 0
    assert scheduler.kv_connector.offloading_manager.num_ready_blocks == 2

    # Step 2：req 1 使用完全不同的 4 块 Prompt 彻底挤出 GPU L1 cached blocks
    req1 = RequestState(Request(1, tuple(range(100, 116)), max_new_tokens=1))
    scheduler.add_requests([req1])
    out1 = scheduler.schedule(clock_ms=2.0)
    assert out1 is not None
    assert out1.kv_connector_metadata is not None
    store_job1 = out1.kv_connector_metadata.store_jobs[0]
    scheduler.commit_step(
        out1,
        _sampled_for(out1),
        clock_ms=3.0,
        kv_connector_output=KVConnectorOutput(
            finished_store_job_ids=(store_job1.job_id,)
        ),
    )
    # 确认 GPU L1 已不再包含 req0 前缀，但 CPU L2 仍有
    probe = RequestState(Request(2, (*prefix, 77), max_new_tokens=1))
    assert scheduler.kv_cache_manager.get_computed_blocks(probe).num_tokens == 0

    # Step 3：空闲 GPU 下 req 2 命中 CPU L2 2 块 -> 自动走 sync_load 当步直入！
    scheduler.add_requests([probe])
    out2 = scheduler.schedule(clock_ms=4.0)
    assert out2 is not None
    assert not scheduler.waiting_for_remote_kvs
    assert len(out2.scheduled_items) == 1
    assert out2.scheduled_items[0].start == 8
    assert out2.scheduled_items[0].num_scheduled_tokens == 1
    assert probe.initial_prefix_cache_hit_tokens == 0
    assert probe.initial_external_cache_hit_tokens == 8
    assert out2.kv_connector_metadata is not None
    assert len(out2.kv_connector_metadata.load_jobs) == 1
    load_job = out2.kv_connector_metadata.load_jobs[0]
    assert not load_job.is_async
    assert len(load_job.cpu_block_ids) == 2
    assert len(load_job.gpu_block_ids) == 2
    assert out2.kv_connector_metadata.store_jobs == ()  # L2 加载块不重复回写 CPU

    # 提交后 GPU L1 重新登记这 2 块，CPU 块解除 pin 保护
    scheduler.commit_step(
        out2,
        _sampled_for(out2),
        clock_ms=5.0,
        kv_connector_output=KVConnectorOutput(finished_load_job_ids=(load_job.job_id,)),
    )
    assert scheduler.kv_cache_manager.num_used_blocks == 0
    assert scheduler.kv_connector.offloading_manager.num_pinned_blocks == 0
    assert scheduler.kv_connector.stats.num_sync_load_jobs == 1
    assert scheduler.kv_connector.stats.num_async_load_jobs == 0
    # 确认 req 2 加载进 GPU 的 2 块已登记至 GPU L1
    probe_after = RequestState(Request(3, (*prefix, 88), max_new_tokens=1))
    assert scheduler.kv_cache_manager.get_computed_blocks(probe_after).num_tokens == 8


def test_scheduler_sync_load_max_blocks_threshold_with_active_running() -> None:
    scheduler = _make_offloading_scheduler(
        block_size=4,
        num_blocks=20,
        max_running_requests=4,
        token_budget=64,
        num_cpu_blocks=16,
        sync_load_max_blocks=2,
    )
    assert isinstance(scheduler.kv_connector, OffloadingConnectorScheduler)

    # 预热 CPU L2：3 块前缀（12 tokens）并清空 GPU L1
    long_prefix = tuple(range(1, 13))
    warm = RequestState(Request(0, (*long_prefix, 99), max_new_tokens=1))
    scheduler.add_requests([warm])
    out_w = scheduler.schedule(0.0)
    assert out_w is not None and out_w.kv_connector_metadata is not None
    scheduler.commit_step(
        out_w,
        _sampled_for(out_w),
        1.0,
        kv_connector_output=KVConnectorOutput(
            finished_store_job_ids=tuple(
                j.job_id for j in out_w.kv_connector_metadata.store_jobs
            )
        ),
    )
    # 仅清空 GPU L1（保留 CPU L2 热缓存）
    scheduler.kv_cache_manager.reset_prefix_cache()

    # 放入一个活跃请求占住 running_queue（确保 has_running_requests == True）
    bg = RequestState(Request(1, (201, 202, 203), max_new_tokens=5))
    scheduler.add_requests([bg])
    out_bg = scheduler.schedule(2.0)
    assert out_bg is not None
    scheduler.commit_step(out_bg, _sampled_for(out_bg), 3.0)
    assert len(scheduler.running_queue) == 1

    # req 2 命中 2 块（<= sync_load_max_blocks=2）-> 走 sync_load 当步直入
    req2 = RequestState(Request(2, (*long_prefix[:8], 55), max_new_tokens=1))
    # req 3 命中 3 块（> sync_load_max_blocks=2）-> 走 async_load
    req3 = RequestState(Request(3, (*long_prefix, 66), max_new_tokens=1))
    scheduler.add_requests([req2, req3])
    out_mix = scheduler.schedule(4.0)
    assert out_mix is not None and out_mix.kv_connector_metadata is not None
    loads = out_mix.kv_connector_metadata.load_jobs
    assert len(loads) == 2
    assert loads[0].is_async is False and len(loads[0].gpu_block_ids) == 2
    assert loads[1].is_async is True and len(loads[1].gpu_block_ids) == 3
    assert [s.request.request_idx for s in scheduler.waiting_for_remote_kvs] == [3]
    assert req3.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req3.batch_slot_idx is None
    assert {item.state.request.request_idx for item in out_mix.scheduled_items} == {1, 2}


# ---------------------------------------------------------------------------
# 5. IterationScheduler: async_load overlap path & WAITING_FOR_REMOTE_KVS
# ---------------------------------------------------------------------------


def test_scheduler_async_load_overlap_no_dirty_hit_and_no_double_stats() -> None:
    scheduler = _make_offloading_scheduler(
        block_size=4,
        num_blocks=20,
        max_running_requests=4,
        token_budget=32,
        num_cpu_blocks=16,
        sync_load_max_blocks=0,
    )
    assert isinstance(scheduler.kv_connector, OffloadingConnectorScheduler)
    prefix = tuple(range(10, 18))  # 2 满块（8 tokens）

    # 1. 预热 CPU L2 并清空 GPU L1
    warm = RequestState(Request(0, (*prefix, 99), max_new_tokens=1))
    scheduler.add_requests([warm])
    out_w = scheduler.schedule(0.0)
    assert out_w is not None and out_w.kv_connector_metadata is not None
    scheduler.commit_step(
        out_w,
        _sampled_for(out_w),
        1.0,
        kv_connector_output=KVConnectorOutput(
            finished_store_job_ids=tuple(
                j.job_id for j in out_w.kv_connector_metadata.store_jobs
            )
        ),
    )
    scheduler.kv_cache_manager.reset_prefix_cache()
    scheduler.reset_run_state()

    # 2. 让 req 1 进入 RUNNING（占用 slot 0）
    req1 = RequestState(Request(1, (500, 501, 502), max_new_tokens=5))
    scheduler.add_requests([req1])
    out1 = scheduler.schedule(2.0)
    assert out1 is not None
    scheduler.commit_step(out1, _sampled_for(out1), 3.0)

    # 3. req 2（命中 CPU L2 2 块）与 req 3（无 L2 命中，常规请求）同批到达
    req2 = RequestState(Request(2, (*prefix, 42), max_new_tokens=2))
    req3 = RequestState(Request(3, (600, 601, 602), max_new_tokens=2))
    scheduler.add_requests([req2, req3])

    out2 = scheduler.schedule(4.0)
    assert out2 is not None and out2.kv_connector_metadata is not None
    # req 2 转入 WAITING_FOR_REMOTE_KVS（不占 batch slot 与 token budget），
    # 同时 req 1 Decode 与 req 3 Prefill 在同一步混批重叠执行！
    assert req2.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req2.batch_slot_idx is None
    assert len(scheduler.kv_cache_manager.block_table(2)) == 2
    assert req2.pending_external_load_tokens == 8
    assert req2.initial_external_cache_hit_tokens == 8
    assert out2.phase is SchedulePhase.MIXED
    assert {item.state.request.request_idx for item in out2.scheduled_items} == {1, 3}
    assert len(out2.kv_connector_metadata.load_jobs) == 1
    async_load_job = out2.kv_connector_metadata.load_jobs[0]
    assert async_load_job.is_async is True

    # 在 req 2 H2D 完成前，同前缀请求 req 4 绝不能误命中 req 2 未写完的 GPU 目标块
    req4_probe = RequestState(Request(4, (*prefix, 77), max_new_tokens=1))
    assert scheduler.kv_cache_manager.get_computed_blocks(req4_probe).num_tokens == 0

    # 4. 本步 commit 时回报 async_load 完成：登记 GPU L1 并插回 WaitingQueue 队首
    scheduler.commit_step(
        out2,
        _sampled_for(out2),
        5.0,
        kv_connector_output=KVConnectorOutput(
            finished_load_job_ids=(async_load_job.job_id,)
        ),
    )
    assert not scheduler.waiting_for_remote_kvs
    assert [s.request.request_idx for s in scheduler.waiting_queue.requests] == [2]
    assert req2.status is RequestStatus.WAITING
    assert req2.cache_length == 8
    assert req2.pending_external_load_tokens == 0
    # H2D 完成后立即可被其他请求在 GPU L1 命中
    assert scheduler.kv_cache_manager.get_computed_blocks(req4_probe).num_tokens == 8

    # 5. 下一步 req 2 直接复用预分配 GPU 块入场，只计算末位 1 Token，且不重复统计 Prompt
    out3 = scheduler.schedule(6.0)
    assert out3 is not None
    assert 2 in out3.admitted_request_ids
    req2_items = [i for i in out3.scheduled_items if i.state.request.request_idx == 2]
    assert len(req2_items) == 1
    assert req2_items[0].start == 8
    assert req2_items[0].num_scheduled_tokens == 1
    # 确认增量块表推送包含了全部 2 个预分配块 + 1 个后缀块
    slot2_deltas = dict(out3.block_table_update.new_blocks_by_batch_slot)[
        req2.batch_slot_idx
    ]
    assert len(slot2_deltas) == 3
    assert list(slot2_deltas) == scheduler.kv_cache_manager.block_table(2)

    # 校验单请求至多计入一次统计（req1: 3 + req2: 9 + req3: 3 = 15）
    assert scheduler.kv_cache_manager.stats.prefix_cache_queried_tokens == 15
    assert scheduler.kv_connector.stats.initial_offload_hit_tokens == 8


# ---------------------------------------------------------------------------
# 6. delay_free_blocks & has_pending_block_frees guard
# ---------------------------------------------------------------------------


def test_delay_free_blocks_and_has_pending_block_frees_prevent_false_preemption_and_oom() -> (
    None
):
    # 5 个物理块（含 null block -> 仅 4 个可用 GPU 块），block_size=4
    scheduler = _make_offloading_scheduler(
        block_size=4,
        num_blocks=5,
        max_running_requests=2,
        token_budget=32,
        num_cpu_blocks=8,
    )
    assert isinstance(scheduler.kv_connector, OffloadingConnectorScheduler)

    # req 0（5 tokens -> 占 2 块，写满 1 块触发 D2H store，max_new_tokens=1 本步即结束）
    # req 1（8 tokens -> 占 2 块，max_new_tokens=3 后续 Decode 跨块需第 3 块）
    req0 = RequestState(Request(0, (1, 2, 3, 4, 5), max_new_tokens=1))
    req1 = RequestState(Request(1, (11, 12, 13, 14, 15, 16, 17, 18), max_new_tokens=3))
    scheduler.add_requests([req0, req1])

    out1 = scheduler.schedule(0.0)
    assert out1 is not None and out1.kv_connector_metadata is not None
    store_jobs = out1.kv_connector_metadata.store_jobs
    assert len(store_jobs) == 2
    req0_slot = req0.batch_slot_idx
    assert req0_slot is not None

    # Step 1 提交时 D2H 均尚未完成：req 0 结束但触发 delay_free_blocks！
    finished1 = scheduler.commit_step(
        out1, _sampled_for(out1), 1.0, kv_connector_output=KVConnectorOutput()
    )
    assert [s.request.request_idx for s in finished1] == [0]
    # batch_slot_idx 照常立即回收（可供新请求复用），但 GPU 物理块延迟释放
    assert scheduler.running_queue.num_free_batch_slots == 1
    assert req0_slot in scheduler.running_queue.free_batch_slots
    assert scheduler.kv_connector.has_pending_block_frees is True
    assert scheduler.kv_cache_manager.num_free_blocks == 0
    assert scheduler.kv_cache_manager.num_used_blocks == 4

    # Step 2：现在仅剩单条活跃请求 req 1，且需分配第 3 个物理块，但 free_blocks == 0！
    # 因 has_pending_block_frees == True：严禁抛出虚假单请求 OOM，也严禁虚假抢占！
    out2 = scheduler.schedule(2.0)
    assert out2 is not None
    assert out2.scheduled_items == ()
    assert out2.num_scheduled_tokens == 0
    assert out2.preempted_request_ids == ()
    assert req1.status is RequestStatus.RUNNING
    assert req1.num_preemptions == 0
    assert req0_slot in out2.block_table_update.retired_batch_slots

    # Step 2 提交回报 D2H 全部完成：unpin + 释放 req 0 延迟 GPU 块
    scheduler.commit_step(
        out2,
        (),
        3.0,
        kv_connector_output=KVConnectorOutput(
            finished_store_job_ids=tuple(j.job_id for j in store_jobs)
        ),
    )
    assert scheduler.kv_connector.has_pending_block_frees is False
    assert scheduler.kv_cache_manager.num_free_blocks == 2  # req 0 的 2 块已释放

    # Step 3：req 1 顺利分配第 3 块并继续 Decode（全程 0 次虚假抢占）
    out3 = scheduler.schedule(4.0)
    assert out3 is not None
    assert [i.state.request.request_idx for i in out3.scheduled_items] == [1]
    assert out3.preempted_request_ids == ()
    scheduler.commit_step(out3, _sampled_for(out3), 5.0)
    assert req1.num_preemptions == 0


def test_has_pending_block_frees_blocks_false_preemption_with_multiple_running() -> None:
    # 7 个物理块（6 个可用块），2 个活跃请求 + 1 个已完成延迟释块请求
    scheduler = _make_offloading_scheduler(
        block_size=4,
        num_blocks=7,
        max_running_requests=3,
        token_budget=32,
        num_cpu_blocks=8,
    )
    assert isinstance(scheduler.kv_connector, OffloadingConnectorScheduler)

    req0 = RequestState(Request(0, (1, 2, 3, 4, 5), max_new_tokens=1))  # 2 块，本步结束
    req1 = RequestState(Request(1, (11, 12, 13, 14, 15, 16, 17, 18), max_new_tokens=3))
    req2 = RequestState(Request(2, (21, 22, 23, 24, 25, 26, 27, 28), max_new_tokens=3))
    scheduler.add_requests([req0, req1, req2])

    out1 = scheduler.schedule(0.0)
    assert out1 is not None and out1.kv_connector_metadata is not None
    store_ids = tuple(j.job_id for j in out1.kv_connector_metadata.store_jobs)
    scheduler.commit_step(
        out1, _sampled_for(out1), 1.0, kv_connector_output=KVConnectorOutput()
    )
    assert scheduler.kv_connector.has_pending_block_frees is True
    assert len(scheduler.running_queue) == 2
    assert scheduler.kv_cache_manager.num_free_blocks == 0

    # req 1 与 req 2 均需要跨块分配，但 has_pending_block_frees 阻止任何虚假驱逐
    out2 = scheduler.schedule(2.0)
    assert out2 is not None
    assert out2.scheduled_items == ()
    assert out2.preempted_request_ids == ()
    assert req1.num_preemptions == 0
    assert req2.num_preemptions == 0
    assert len(scheduler.running_queue) == 2

    # 释放 store 后两请求均可零抢占推进
    scheduler.commit_step(
        out2,
        (),
        3.0,
        kv_connector_output=KVConnectorOutput(finished_store_job_ids=store_ids),
    )
    out3 = scheduler.schedule(4.0)
    assert out3 is not None
    assert len(out3.scheduled_items) == 2
    assert out3.preempted_request_ids == ()


# ---------------------------------------------------------------------------
# 7. Preemption while D2H in flight + recovery from CPU L2
# ---------------------------------------------------------------------------


def test_preemption_pins_inflight_store_and_recovers_prefix_from_cpu_l2() -> None:
    # 6 个物理块（5 个可用 GPU 块），block_size=4
    scheduler = _make_offloading_scheduler(
        block_size=4,
        num_blocks=6,
        max_running_requests=2,
        token_budget=32,
        num_cpu_blocks=8,
    )
    assert isinstance(scheduler.kv_connector, OffloadingConnectorScheduler)

    # req 0 占 3 块（12 tokens，需第 4 块），req 1 占 2 块（8 tokens）-> 共 5 块满
    req0 = RequestState(Request(0, tuple(range(1, 13)), max_new_tokens=3))
    req1 = RequestState(Request(1, tuple(range(101, 109)), max_new_tokens=2))
    scheduler.add_requests([req0, req1])

    out1 = scheduler.schedule(0.0)
    assert out1 is not None and out1.kv_connector_metadata is not None
    store_jobs = out1.kv_connector_metadata.store_jobs
    assert len(store_jobs) == 2
    req1_store_job = store_jobs[1]
    req1_gpu_blocks = req1_store_job.gpu_block_ids
    assert len(req1_gpu_blocks) == 2
    # Store 已 pin 住 req1 的 2 个源 GPU 块（ref_cnt == 2）
    for bid in req1_gpu_blocks:
        assert scheduler.kv_cache_manager.block_pool.blocks[bid].ref_cnt == 2

    # Step 1 提交：两请求均未结束，但 D2H 仍在途（无 delay_free_blocks，故允许真实抢占）
    scheduler.commit_step(
        out1, _sampled_for(out1), 1.0, kv_connector_output=KVConnectorOutput()
    )
    assert scheduler.kv_connector.has_pending_block_frees is False

    # Step 2：先完成 store_jobs[0] 并保留 req1_store_job 在途，
    # 驱逐 req1 后验证其 2 个源块仍受 pin 保护（ref_cnt == 1），绝不被覆写
    scheduler.apply_kv_transfer_completions(
        KVConnectorOutput(finished_store_job_ids=(store_jobs[0].job_id,)),
        1.5,
    )
    preempted: list[int] = []
    scheduler._preempt_victim(req1, preempted)
    assert preempted == [1]
    for bid in req1_gpu_blocks:
        assert scheduler.kv_cache_manager.block_pool.blocks[bid].ref_cnt == 1

    # req1 的 D2H 完成后：源 GPU 块安全 unpin 归零，且 CPU L2 已就绪（无 double-free）
    scheduler.apply_kv_transfer_completions(
        KVConnectorOutput(finished_store_job_ids=(req1_store_job.job_id,)),
        1.8,
    )
    for bid in req1_gpu_blocks:
        assert scheduler.kv_cache_manager.block_pool.blocks[bid].ref_cnt == 0
    assert scheduler.kv_connector.offloading_manager.num_ready_blocks == 5

    # 完成 req0 并清空 GPU L1，验证被抢占的 req1 恢复时自动从 CPU L2 恢复全部 2 块前缀
    out2 = scheduler.schedule(2.0)
    assert out2 is not None
    # 完成 req0
    while req0.status is RequestStatus.RUNNING:
        if out2 is None:
            break
        scheduler.commit_step(out2, _sampled_for(out2), 3.0)
        if req0.status is RequestStatus.RUNNING:
            out2 = scheduler.schedule(4.0)
    # 排空 req0 全部剩余 store 后清空 GPU L1（仅留 CPU L2）
    assert scheduler.kv_connector.has_pending_transfers is False
    scheduler.kv_cache_manager.reset_prefix_cache()

    # req1（all_token_ids 长度 9 = 8 Prompt + 1 生成 Token）从 WaitingQueue 恢复：
    # GPU L1=0，CPU L2 命中前 2 块（8 tokens）-> 仅重算末位 1 Token（start=8）！
    out_rec = scheduler.schedule(5.0)
    assert out_rec is not None and out_rec.kv_connector_metadata is not None
    assert len(out_rec.kv_connector_metadata.load_jobs) == 1
    assert len(out_rec.scheduled_items) == 1
    rec_item = out_rec.scheduled_items[0]
    assert rec_item.state is req1
    assert rec_item.start == 8
    assert rec_item.num_scheduled_tokens == 1
    assert (
        out_rec.num_recomputed_tokens == 0
    )  # [8, 9) 为已生成第 9 个 Token，未在旧 max_computed=8 内


# ---------------------------------------------------------------------------
# 8. Store deduplication, concurrency deadlock guard & tiny-pool reclaim
# ---------------------------------------------------------------------------


def test_same_step_duplicate_hash_store_deduplication_and_reset_semantics() -> None:
    scheduler = _make_offloading_scheduler(
        block_size=4,
        num_blocks=16,
        max_running_requests=4,
        token_budget=64,
        num_cpu_blocks=8,
    )
    assert isinstance(scheduler.kv_connector, OffloadingConnectorScheduler)
    shared_prefix = (1, 2, 3, 4, 5, 6, 7, 8)
    req0 = RequestState(Request(0, (*shared_prefix, 90), max_new_tokens=1))
    req1 = RequestState(Request(1, (*shared_prefix, 91), max_new_tokens=1))
    scheduler.add_requests([req0, req1])

    out = scheduler.schedule(0.0)
    assert out is not None and out.kv_connector_metadata is not None
    # 两请求同一步计算相同前 2 块：只发射 1 笔 StoreJobSpec，零重复 D2H
    assert len(out.kv_connector_metadata.store_jobs) == 1
    store_job = out.kv_connector_metadata.store_jobs[0]
    assert len(store_job.cpu_block_ids) == 2

    scheduler.commit_step(
        out,
        _sampled_for(out),
        1.0,
        kv_connector_output=KVConnectorOutput(finished_store_job_ids=(store_job.job_id,)),
    )
    assert not scheduler.has_unfinished_requests

    # reset_run_state() 保留热 L2 缓存，仅复位每轮统计与控制态
    scheduler.reset_run_state()
    assert scheduler.kv_connector.offloading_manager.num_ready_blocks == 2
    assert scheduler.kv_connector.stats.num_async_store_jobs == 0
    assert scheduler.kv_connector.offloading_manager.stats.peak_used_cpu_blocks == 2

    # reset_prefix_cache() 同步清空 GPU L1 与 CPU L2，随后 reset_run_state() 归零峰值
    scheduler.reset_prefix_cache()
    assert scheduler.kv_cache_manager.block_pool.num_cached_blocks == 0
    assert scheduler.kv_connector.offloading_manager.num_ready_blocks == 0
    scheduler.reset_run_state()
    assert scheduler.kv_connector.offloading_manager.stats.peak_used_cpu_blocks == 0


def test_async_load_concurrency_cap_and_tiny_pool_reclaim() -> None:
    # capacity=2, 仅 5 个可用 GPU 块（num_blocks=6）
    scheduler = _make_offloading_scheduler(
        block_size=4,
        num_blocks=6,
        max_running_requests=2,
        token_budget=32,
        num_cpu_blocks=8,
        sync_load_max_blocks=0,
    )
    assert isinstance(scheduler.kv_connector, OffloadingConnectorScheduler)
    prefix = (1, 2, 3, 4, 5, 6, 7, 8)

    # 预热 CPU L2（2 块）并清空 GPU L1
    warm = RequestState(Request(0, (*prefix, 9), max_new_tokens=1))
    scheduler.add_requests([warm])
    out_w = scheduler.schedule(0.0)
    assert out_w is not None and out_w.kv_connector_metadata is not None
    scheduler.commit_step(
        out_w,
        _sampled_for(out_w),
        1.0,
        kv_connector_output=KVConnectorOutput(
            finished_store_job_ids=tuple(
                j.job_id for j in out_w.kv_connector_metadata.store_jobs
            )
        ),
    )
    scheduler.kv_cache_manager.reset_prefix_cache()
    scheduler.reset_run_state()

    # req1 进入 RUNNING（占 2 块：8 tokens，下一步 Decode 跨块需第 3 块）
    req1 = RequestState(
        Request(1, (201, 202, 203, 204, 205, 206, 207, 208), max_new_tokens=4)
    )
    scheduler.add_requests([req1])
    out1 = scheduler.schedule(2.0)
    assert out1 is not None and out1.kv_connector_metadata is not None
    scheduler.commit_step(
        out1,
        _sampled_for(out1),
        3.0,
        kv_connector_output=KVConnectorOutput(
            finished_store_job_ids=tuple(
                j.job_id for j in out1.kv_connector_metadata.store_jobs
            )
        ),
    )

    # req2 与 req3 均命中 CPU L2 2 块；capacity=2 且 running=1，故最多 1 个进
    # WAITING_FOR_REMOTE_KVS（并发上限守卫）
    req2 = RequestState(Request(2, (*prefix, 10), max_new_tokens=1))
    req3 = RequestState(Request(3, (*prefix, 11), max_new_tokens=1))
    scheduler.add_requests([req2, req3])
    out2 = scheduler.schedule(4.0)
    assert out2 is not None
    assert out2.kv_connector_metadata is None
    # req1 Decode 跨块占第 3 块，剩余 2 块不足覆盖 req2 全 Prompt（需 3 块），
    # 死锁防线阻止 req2 发起无后缀余量的 async_load！
    assert not scheduler.waiting_for_remote_kvs
    assert [i.state.request.request_idx for i in out2.scheduled_items] == [1]

    # 若扩为 7 个物理块（6 个可用块）：req1 占 3 块，req2 刚好满足全 Prompt 3 块进
    # WAITING_FOR_REMOTE_KVS，同时 req3 被并发上限 capacity=2 挡在 WaitingQueue
    scheduler2 = _make_offloading_scheduler(
        block_size=4,
        num_blocks=7,
        max_running_requests=2,
        token_budget=32,
        num_cpu_blocks=8,
        sync_load_max_blocks=0,
    )
    warm2 = RequestState(Request(0, (*prefix, 9), max_new_tokens=1))
    scheduler2.add_requests([warm2])
    ow2 = scheduler2.schedule(0.0)
    assert ow2 is not None and ow2.kv_connector_metadata is not None
    scheduler2.commit_step(
        ow2,
        _sampled_for(ow2),
        1.0,
        kv_connector_output=KVConnectorOutput(
            finished_store_job_ids=tuple(
                j.job_id for j in ow2.kv_connector_metadata.store_jobs
            )
        ),
    )
    scheduler2.kv_cache_manager.reset_prefix_cache()
    scheduler2.reset_run_state()

    r1 = RequestState(
        Request(1, (201, 202, 203, 204, 205, 206, 207, 208), max_new_tokens=6)
    )
    scheduler2.add_requests([r1])
    o1 = scheduler2.schedule(2.0)
    assert o1 is not None and o1.kv_connector_metadata is not None
    scheduler2.commit_step(
        o1,
        _sampled_for(o1),
        3.0,
        kv_connector_output=KVConnectorOutput(
            finished_store_job_ids=tuple(
                j.job_id for j in o1.kv_connector_metadata.store_jobs
            )
        ),
    )

    r2 = RequestState(Request(2, (*prefix, 10), max_new_tokens=1))
    r3 = RequestState(Request(3, (*prefix, 11), max_new_tokens=1))
    scheduler2.add_requests([r2, r3])
    o2 = scheduler2.schedule(4.0)
    assert o2 is not None and o2.kv_connector_metadata is not None
    assert [s.request.request_idx for s in scheduler2.waiting_for_remote_kvs] == [2]
    assert [s.request.request_idx for s in scheduler2.waiting_queue.requests] == [3]
    load_job = o2.kv_connector_metadata.load_jobs[0]
    assert load_job.is_async is True
    # 回报 r2 加载完成（回到 WaitingQueue 队首，持有 2 块，r1 持有 3 块，仅剩 1 块空闲）
    scheduler2.commit_step(
        o2,
        _sampled_for(o2),
        5.0,
        kv_connector_output=KVConnectorOutput(finished_load_job_ids=(load_job.job_id,)),
    )
    assert scheduler2.waiting_queue.requests[0] is r2
    assert r2.cache_length == 8

    # 让 r1 消费掉剩余块并验证全部请求正常完成（零死锁、零 OOM）
    step_clock = 6.0
    while scheduler2.has_unfinished_requests:
        out_step = scheduler2.schedule(step_clock)
        assert out_step is not None
        meta = out_step.kv_connector_metadata
        conn_out = KVConnectorOutput(
            finished_load_job_ids=(
                tuple(j.job_id for j in meta.load_jobs) if meta is not None else ()
            ),
            finished_store_job_ids=(
                tuple(j.job_id for j in meta.store_jobs) if meta is not None else ()
            ),
        )
        scheduler2.commit_step(
            out_step,
            _sampled_for(out_step),
            step_clock + 0.5,
            kv_connector_output=conn_out,
        )
        step_clock += 1.0
    assert r1.status is RequestStatus.FINISHED
    assert r2.status is RequestStatus.FINISHED
    assert r3.status is RequestStatus.FINISHED
    assert scheduler2.kv_cache_manager.num_used_blocks == 0


def test_multi_store_delayed_free_waits_for_all_inflight_stores() -> None:
    # token_budget=4 使 8-token Prompt 分两步 chunked prefill，连续产生 2 笔 StoreJobSpec
    scheduler = _make_offloading_scheduler(
        block_size=4,
        num_blocks=8,
        max_running_requests=2,
        token_budget=4,
        num_cpu_blocks=8,
    )
    assert isinstance(scheduler.kv_connector, OffloadingConnectorScheduler)

    req0 = RequestState(Request(0, (1, 2, 3, 4, 5, 6, 7, 8), max_new_tokens=1))
    scheduler.add_requests([req0])

    # Chunk 1 [0, 4) -> 产出 StoreJobSpec #1（仍在途）
    out1 = scheduler.schedule(0.0)
    assert out1 is not None and out1.kv_connector_metadata is not None
    assert len(out1.kv_connector_metadata.store_jobs) == 1
    store1 = out1.kv_connector_metadata.store_jobs[0]
    scheduler.commit_step(
        out1, _sampled_for(out1), 1.0, kv_connector_output=KVConnectorOutput()
    )

    # Chunk 2 [4, 8) -> 产出 StoreJobSpec #2（仍在途），且 req0 在本步结束！
    out2 = scheduler.schedule(2.0)
    assert out2 is not None and out2.kv_connector_metadata is not None
    assert len(out2.kv_connector_metadata.store_jobs) == 1
    store2 = out2.kv_connector_metadata.store_jobs[0]
    finished = scheduler.commit_step(
        out2, _sampled_for(out2), 3.0, kv_connector_output=KVConnectorOutput()
    )
    assert [s.request.request_idx for s in finished] == [0]
    assert scheduler.kv_connector.has_pending_block_frees is True
    assert scheduler.has_unfinished_requests is True

    # 仅完成 store1：仍有 store2 在途，req0 的延迟 GPU 块绝不可提前释放
    scheduler.apply_kv_transfer_completions(
        KVConnectorOutput(finished_store_job_ids=(store1.job_id,)),
        3.5,
    )
    assert scheduler.kv_connector.has_pending_block_frees is True
    assert scheduler.kv_cache_manager.num_used_blocks == 2

    # 完成 store2：两笔在途卸载全部落盘，延迟 GPU 块彻底释放归零
    scheduler.apply_kv_transfer_completions(
        KVConnectorOutput(finished_store_job_ids=(store2.job_id,)),
        4.0,
    )
    assert scheduler.kv_connector.has_pending_block_frees is False
    assert scheduler.has_unfinished_requests is False
    assert scheduler.kv_cache_manager.num_used_blocks == 0
    assert scheduler.kv_connector.offloading_manager.num_ready_blocks == 2


def test_tiny_pool_reclaims_waiting_remote_blocks_without_oom_or_double_stats() -> None:
    # 6 个可用 GPU 块（num_blocks=7），capacity=2
    scheduler = _make_offloading_scheduler(
        block_size=4,
        num_blocks=7,
        max_running_requests=2,
        token_budget=32,
        num_cpu_blocks=8,
        sync_load_max_blocks=0,
    )
    assert isinstance(scheduler.kv_connector, OffloadingConnectorScheduler)
    prefix = (10, 11, 12, 13, 14, 15, 16, 17)  # 2 full blocks

    # 预热 CPU L2（2 块）并清空 GPU L1
    warm = RequestState(Request(0, (*prefix, 99), max_new_tokens=1))
    scheduler.add_requests([warm])
    ow = scheduler.schedule(0.0)
    assert ow is not None and ow.kv_connector_metadata is not None
    scheduler.commit_step(
        ow,
        _sampled_for(ow),
        1.0,
        kv_connector_output=KVConnectorOutput(
            finished_store_job_ids=tuple(
                j.job_id for j in ow.kv_connector_metadata.store_jobs
            )
        ),
    )
    scheduler.kv_cache_manager.reset_prefix_cache()
    scheduler.reset_run_state()

    # r1（8 tokens -> 2 块，后续 Decode 需增至第 4 块）先进入 RUNNING
    r1 = RequestState(Request(1, (1, 2, 3, 4, 5, 6, 7, 8), max_new_tokens=6))
    scheduler.add_requests([r1])
    o1 = scheduler.schedule(2.0)
    assert o1 is not None and o1.kv_connector_metadata is not None
    scheduler.commit_step(
        o1,
        _sampled_for(o1),
        3.0,
        kv_connector_output=KVConnectorOutput(
            finished_store_job_ids=tuple(
                j.job_id for j in o1.kv_connector_metadata.store_jobs
            )
        ),
    )

    # r2（2 块前缀 + 1 后缀 = 需 3 块）与 r1 并发到达：r1 Decode 升至 3 块，r2 预留 2 块
    # 进入 WAITING_FOR_REMOTE_KVS（空闲剩 1 块）
    r2 = RequestState(Request(2, (*prefix, 88), max_new_tokens=1))
    scheduler.add_requests([r2])
    o2 = scheduler.schedule(4.0)
    assert o2 is not None and o2.kv_connector_metadata is not None
    load_job = o2.kv_connector_metadata.load_jobs[0]
    scheduler.commit_step(
        o2,
        _sampled_for(o2),
        5.0,
        kv_connector_output=KVConnectorOutput(finished_load_job_ids=(load_job.job_id,)),
    )
    assert r2.cache_length == 8

    # 手工构造单条在途请求耗尽剩余 1 块且再需 1 块时的极端小池场景（模拟长 Decode 跨越）
    scheduler.kv_cache_manager.allocate_slots(1, 4)  # r1 现占 4 块，r2 占 2 块 -> 0 空闲
    assert scheduler.kv_cache_manager.num_free_blocks == 0
    # 触发 _allocate_running_slots 为唯一在途请求 r1 再分配 1 块：
    # 应回收 r2 预分配块而非 OOM
    allocated = scheduler._allocate_running_slots(
        r1, 4, protected=set(), preempted_ids=[]
    )
    assert allocated is not None and len(allocated) == 1
    assert r2.cache_length == 0
    # r2 释放后重入也不会重复计入 Prompt 统计
    scheduler.kv_cache_manager.free(1)
    scheduler.running_queue.retire([r1])
    out_r2 = scheduler.schedule(6.0)
    assert out_r2 is not None
    assert scheduler.kv_connector.stats.initial_offload_hit_tokens == 8
    assert scheduler.kv_cache_manager.stats.prefix_cache_queried_tokens == 8 + 9
    assert r2.initial_remote_kv_wait_ms == pytest.approx(1.0)
    assert r2.admitted_ms == pytest.approx(6.0)


def test_initial_remote_kv_wait_ms_split_from_queue_ms_and_post_admission_isolation() -> (
    None
):
    """验证 WAITING_FOR_REMOTE_KVS 停留时间从 queue_ms 精确拆出：
    1. 首次入场前停留记入 initial_remote_kv_wait_ms，满足 ttft_ms == queue_ms +
       initial_remote_kv_wait_ms + prefill_ms；
    2. 首次入场前被回收并二次进入 WAITING_FOR_REMOTE_KVS 时准确累加；
    3. 首次入场后（admitted_ms 已固定）被抢占恢复再次进入 WAITING_FOR_REMOTE_KVS，
       不污染 initial_remote_kv_wait_ms 与 queue_ms（严防负 queue_ms）。
    """
    scheduler = _make_offloading_scheduler(
        block_size=4,
        num_blocks=16,
        max_running_requests=2,
        token_budget=32,
        num_cpu_blocks=8,
        sync_load_max_blocks=0,
    )
    assert isinstance(scheduler.kv_connector, OffloadingConnectorScheduler)
    prefix = (10, 11, 12, 13, 14, 15, 16, 17)  # 2 整块

    # 预热 CPU L2（2 块）并清空 GPU L1
    warm = RequestState(Request(0, (*prefix, 99), max_new_tokens=1, arrival_ms=0.0))
    scheduler.add_requests([warm])
    ow = scheduler.schedule(0.0)
    assert ow is not None and ow.kv_connector_metadata is not None
    scheduler.commit_step(
        ow,
        _sampled_for(ow),
        1.0,
        kv_connector_output=KVConnectorOutput(
            finished_store_job_ids=tuple(
                j.job_id for j in ow.kv_connector_metadata.store_jobs
            )
        ),
    )
    scheduler.kv_cache_manager.reset_prefix_cache()
    scheduler.reset_run_state()

    # 1. r1 在 t=2.0 入场持续运行，使后续 L2 命中请求进入 WAITING_FOR_REMOTE_KVS
    r1 = RequestState(Request(1, (1, 2, 3, 4, 5), max_new_tokens=10, arrival_ms=2.0))
    scheduler.add_requests([r1])
    o1 = scheduler.schedule(2.0)
    assert o1 is not None
    scheduler.commit_step(o1, _sampled_for(o1), 5.0)

    # 2. r2 于 t=3.0 到达，在 WaitingQueue 等到 t=5.0（2.0 ms）后进入
    #    WAITING_FOR_REMOTE_KVS，在 t=9.0（4.0 ms）完成第一次 H2D
    r2 = RequestState(Request(2, (*prefix, 88), max_new_tokens=2, arrival_ms=3.0))
    scheduler.add_requests([r2])
    o2 = scheduler.schedule(5.0)
    assert o2 is not None and o2.kv_connector_metadata is not None
    assert r2.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    assert r2.initial_remote_kv_wait_start_ms == pytest.approx(5.0)
    load1 = o2.kv_connector_metadata.load_jobs[0]
    scheduler.commit_step(
        o2,
        _sampled_for(o2),
        9.0,
        kv_connector_output=KVConnectorOutput(finished_load_job_ids=(load1.job_id,)),
    )
    assert r2.initial_remote_kv_wait_start_ms is None
    assert r2.initial_remote_kv_wait_ms == pytest.approx(4.0)
    assert r2.admitted_ms is None

    def _evict_free_gpu_cached_blocks() -> None:
        pool = scheduler.kv_cache_manager.block_pool
        free_count = pool.free_block_queue.num_free_blocks
        if free_count > 0:
            pool.free(pool.allocate(free_count))

    # 模拟首次入场前被回收，随后在 t=10.0（额外排队 1.0 ms）二次进入
    # WAITING_FOR_REMOTE_KVS，并在 t=13.0（额外等待 3.0 ms）完成第二次 H2D
    assert scheduler._reclaim_one_waiting_remote_blocks() is True
    _evict_free_gpu_cached_blocks()
    o3 = scheduler.schedule(10.0)
    assert o3 is not None and o3.kv_connector_metadata is not None
    assert r2.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    assert r2.initial_remote_kv_wait_start_ms == pytest.approx(10.0)
    load2 = o3.kv_connector_metadata.load_jobs[0]
    scheduler.commit_step(
        o3,
        _sampled_for(o3),
        13.0,
        kv_connector_output=KVConnectorOutput(finished_load_job_ids=(load2.job_id,)),
    )
    assert r2.initial_remote_kv_wait_ms == pytest.approx(7.0)  # 4.0 + 3.0

    # r2 在 t=15.0（额外排队 2.0 ms）正式入场，t=18.0 产出首 Token（prefill 3.0 ms）
    o4 = scheduler.schedule(15.0)
    assert o4 is not None
    assert r2.status is RequestStatus.RUNNING
    assert r2.admitted_ms == pytest.approx(15.0)
    scheduler.commit_step(o4, _sampled_for(o4), 18.0)
    assert r2.first_token_ms == pytest.approx(18.0)

    # 3. 首次入场后被抢占并重入 WAITING_FOR_REMOTE_KVS（t=20.0 -> t=35.0，远超初始排队）
    preempted: list[int] = []
    scheduler._preempt_victim(r2, preempted)
    assert preempted == [2]
    _evict_free_gpu_cached_blocks()
    o5 = scheduler.schedule(20.0)
    assert o5 is not None and o5.kv_connector_metadata is not None
    assert r2.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    assert r2.initial_remote_kv_wait_start_ms is None  # 已入场后不污染初始等待时长
    load3 = o5.kv_connector_metadata.load_jobs[0]
    scheduler.commit_step(
        o5,
        _sampled_for(o5),
        35.0,
        kv_connector_output=KVConnectorOutput(finished_load_job_ids=(load3.job_id,)),
    )
    assert r2.initial_remote_kv_wait_ms == pytest.approx(7.0)

    # 恢复并完成 r2 的第 2 个输出 Token（t=40.0）
    o6 = scheduler.schedule(36.0)
    assert o6 is not None
    finished = scheduler.commit_step(o6, _sampled_for(o6), 40.0)
    assert any(s.request.request_idx == 2 for s in finished)

    metrics = r2.to_request_metrics()
    assert metrics.initial_remote_kv_wait_ms == pytest.approx(7.0)
    assert metrics.queue_ms == pytest.approx(5.0)  # (5-3) + (10-9) + (15-13)
    assert metrics.prefill_ms == pytest.approx(3.0)  # 18 - 15
    assert metrics.ttft_ms == pytest.approx(15.0)  # 18 - 3
    assert metrics.ttft_ms == pytest.approx(
        metrics.queue_ms + metrics.initial_remote_kv_wait_ms + metrics.prefill_ms
    )
