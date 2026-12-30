"""快速自检：用很小的随机模型检查核心代码，不需要下载真实权重，CPU 数秒内完成。

入口：mini-infra verify smoke。同一份逻辑也被 tests/unit/test_model_smoke.py 复用。
"""

import dataclasses
import json
import tempfile
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors.torch import save_file

from mini_infra.config import (
    BatchingMethod,
    ChunkedPrefillConfig,
    DenseCacheConfig,
    EngineConfig,
    KVOffloadingConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    SpeculativeConfig,
    TokenBudgetConfig,
)
from mini_infra.core import (
    KVCacheManager,
    SchedulePhase,
    make_requests,
)
from mini_infra.engine import (
    ScheduleEvent,
    run_scheduler,
)
from mini_infra.entrypoints import GenerationOptions, generate
from mini_infra.model import ModelConfig, Qwen3Config, Qwen3ForCausalLM
from mini_infra.model.legacy import (
    DENSE_EAGER_ATTENTION_BACKEND,
    PastKeyValue,
    RawDenseAttentionMetadata,
    ensure_dense_model,
)
from mini_infra.verification.numerics import (
    FLOAT32_LOGITS_ATOL,
    all_step_logit_errors,
)
from mini_infra.worker import (
    BlockTableUpdate,
    ModelRunner,
    SeqInput,
    ensure_resource_pool,
    open_resource_pool,
)
from mini_infra.worker.legacy import left_pad_sequences


def save_model_dir(model: Qwen3ForCausalLM, directory: Path) -> ModelConfig:
    """将任意 Qwen3ForCausalLM（支持 tie/untie）落盘为本地目录并返回 ModelConfig。"""
    directory.mkdir(parents=True, exist_ok=True)
    cfg = model.config
    (directory / "config.json").write_text(
        json.dumps(dataclasses.asdict(cfg)), encoding="utf-8"
    )
    weights = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if (not cfg.tie_word_embeddings) or k != "lm_head.weight"
    }
    save_file(weights, str(directory / "model.safetensors"))
    return ModelConfig(
        str(directory),
        arch_config=cfg,
        dtype=cfg.torch_dtype,
        resolved_dir=str(directory.resolve()),
    )


def build_tiny_model():
    torch.manual_seed(0)
    # 缩小所有维度，使自检可以在 CPU 上几秒内完成。
    config = Qwen3Config(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype="float32",
        tie_word_embeddings=True,
    )
    config.validate()
    return Qwen3ForCausalLM(config).eval()


def dense_eager_forward(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    past_key_values: Sequence[PastKeyValue] | None = None,
) -> tuple[torch.Tensor, list[PastKeyValue]]:
    """无 Runner 验证/测试场景的 Dense eager 前向封装：在模型外构建专属 metadata 后调用
    model(...)。"""
    past_len = 0 if not past_key_values else past_key_values[0][0].shape[2]
    if attention_mask is None:
        batch_size, query_len = input_ids.shape
        attention_mask = torch.ones(
            (batch_size, past_len + query_len), dtype=torch.bool, device=input_ids.device
        )
    dense_model = ensure_dense_model(model)
    builder = DENSE_EAGER_ATTENTION_BACKEND.get_builder_cls()(
        next(dense_model.parameters()).dtype
    )
    attn_metadata = builder.build(
        RawDenseAttentionMetadata(attention_mask=attention_mask, past_len=past_len)
    )
    return dense_model(
        input_ids,
        position_ids=position_ids,
        attn_metadata=attn_metadata,
        attn_backend=DENSE_EAGER_ATTENTION_BACKEND,
        past_key_values=past_key_values,
    )


def check_output_shape_and_tied_weights(model):
    with torch.inference_mode():
        logits, _ = dense_eager_forward(model, torch.tensor([[1, 2, 3]]))

    assert logits.shape == (1, 3, model.config.vocab_size)
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()


def check_causal_mask(model):
    # 两个输入只有最后一个 Token 不同。若 causal mask 正确，前两个位置
    # 的输出不应该受最后一个 Token 影响。
    with torch.inference_mode():
        first, _ = dense_eager_forward(model, torch.tensor([[1, 2, 3]]))
        second, _ = dense_eager_forward(model, torch.tensor([[1, 2, 4]]))

    assert torch.allclose(first[:, :2, :], second[:, :2, :], atol=1e-6)


def check_kv_cache_correctness(model):
    """验证 Dense KV Cache 增量路径与全量重算路径输出完全一致。"""
    prompt = torch.tensor([[1, 2, 3]])
    config = model.config

    # past_key_values=None 即 Prefill：Logits 与全量重算天然一致，同时产出可复用的历史键
    # 值。
    with torch.inference_mode():
        baseline_logits, present = dense_eager_forward(model, prompt)

    assert len(present) == config.num_hidden_layers
    assert present[0][0].shape[2] == 3
    expected_shape = (1, config.num_key_value_heads, 3, config.head_dim)
    for key, value in present:
        assert tuple(key.shape) == expected_shape
        assert tuple(value.shape) == expected_shape

    expected_bytes = (
        2
        * config.num_hidden_layers
        * config.num_key_value_heads
        * config.head_dim
        * 3
        * torch.tensor([], dtype=torch.float32).element_size()
    )
    actual_bytes = sum(
        (key.numel() + value.numel()) * key.element_size() for key, value in present
    )
    assert actual_bytes == expected_bytes
    assert baseline_logits.shape == (1, 3, config.vocab_size)

    # 单步 Decode 验证：把上一步的 present_key_values 经 past_key_values 喂回去即可增量追
    # 加。
    next_input = torch.tensor([[4]])
    full_context = torch.cat((prompt, next_input), dim=1)
    with torch.inference_mode():
        full_logits, _ = dense_eager_forward(model, full_context)
        cached_logits, present = dense_eager_forward(
            model, next_input, past_key_values=present
        )

    assert torch.allclose(full_logits[:, -1, :], cached_logits[:, -1, :], atol=1e-5)
    assert present[0][0].shape[2] == 4


def check_fixed_batching(model_config: ModelConfig):
    """验证左 Padding、请求隔离、completion_step 指标与非法 Mask 拒绝。"""
    device = torch.device("cpu")
    request_a = [3, 5, 7, 9]
    request_b = [11, 13]
    request_c = [17, 19]

    input_ids, attention_mask, position_ids, prompt_lengths = left_pad_sequences(
        [request_a, request_b], 0, device
    )
    assert input_ids.tolist() == [[3, 5, 7, 9], [0, 0, 11, 13]]
    assert attention_mask.tolist() == [[True] * 4, [False, False, True, True]]
    assert position_ids.tolist() == [[0, 1, 2, 3], [0, 0, 0, 1]]
    assert prompt_lengths.tolist() == [4, 2]
    print("左 Padding、Position IDs、请求隔离、排列不变性检查通过")

    with ensure_resource_pool() as pool:
        model = pool.acquire_model(model_config, device)
        config = model.config
        fixed_batching_config = EngineConfig(
            DenseCacheConfig(), batching_method=BatchingMethod.FIXED
        )
        logits_opts = GenerationOptions(
            eos_token_id=-1,
            stop_on_eos=False,
            logits_capture="all-steps",
        )
        single = generate(
            fixed_batching_config,
            model_config,
            device,
            [request_a],
            4,
            options=logits_opts,
        )
        paired = generate(
            fixed_batching_config,
            model_config,
            device,
            [request_b, request_a],
            [4, 4],
            options=logits_opts,
        )
        replaced = generate(
            fixed_batching_config,
            model_config,
            device,
            [request_c, request_a],
            [4, 4],
            options=logits_opts,
        )

        assert (
            single.sequences[0].token_ids
            == paired.sequences[1].token_ids
            == replaced.sequences[1].token_ids
        )
        for step in range(4):
            assert torch.allclose(
                single.trace.logits_trace[step][0],
                paired.trace.logits_trace[step][1],
                atol=1e-5,
            )
            assert torch.allclose(
                paired.trace.logits_trace[step][1],
                replaced.trace.logits_trace[step][1],
                atol=1e-5,
            )

        base_opts = GenerationOptions(eos_token_id=-1, stop_on_eos=False)
        batched = generate(
            fixed_batching_config,
            model_config,
            device,
            [request_a, request_b],
            [2, 4],
            options=base_opts,
        )
        assert batched.trace.num_active_tokens_per_step == [2, 2, 1, 1]
        assert [s.completion_step for s in batched.sequences] == [2, 4]
        assert abs(batched.batch_info.slot_utilization - 0.75) < 1e-12
        expected_bytes = (
            2
            * config.num_hidden_layers
            * 2
            * config.num_key_value_heads
            * config.head_dim
            * 7
            * 4
        )
        assert (
            abs(
                batched.memory.kv_cache.peak_live_kv_cache_mb - expected_bytes / (1024**2)
            )
            < 1e-12
        )
        print("Batched KV Cache、completion_step 和利用率检查通过")

        # 串行 baseline（单请求 generate 路径）与 Batch 输出的 Token 应完全一致。
        serial = generate(
            EngineConfig(DenseCacheConfig()),
            model_config,
            device,
            [request_a, request_b],
            [2, 4],
            options=base_opts,
        )
        assert [s.token_ids for s in serial.sequences] == [
            s.token_ids for s in batched.sequences
        ]
        print("Batch 与串行输出一致性检查通过")

        # 非法 Cache batch 维和错误长度的 Attention Mask 必须被拒绝。
        prefill_ids = torch.tensor([request_a])
        with torch.inference_mode():
            _, present = dense_eager_forward(model, prefill_ids)
            try:
                wrong_meta = DENSE_EAGER_ATTENTION_BACKEND.get_builder_cls()(
                    torch.float32
                ).build(
                    RawDenseAttentionMetadata(
                        attention_mask=torch.ones((1, 1), dtype=torch.bool),
                        past_len=0,
                    )
                )
                ensure_dense_model(model)(
                    prefill_ids[:, -1:],
                    attn_metadata=wrong_meta,
                    attn_backend=DENSE_EAGER_ATTENTION_BACKEND,
                    past_key_values=present,
                )
            except ValueError:
                pass
            else:
                raise AssertionError("错误长度的 Attention Mask 未被拒绝")


def check_continuous_batching(model_config: ModelConfig):
    """验证 Continuous Batching 动态加入退出、FCFS 队列调度与串行 baseline 输出完全
    一致。"""
    device = torch.device("cpu")
    sequences = [
        [3, 5, 7, 9],
        [11, 13],
        [17, 19, 23],
        [29, 31, 37, 41, 43],
    ]
    budgets = [2, 4, 3, 2]

    with ensure_resource_pool():
        # 1. 统一 generate 接口分发验证（多请求异构预算）
        continuous_config = EngineConfig(
            DenseCacheConfig(), batching_method=BatchingMethod.CONTINUOUS
        )
        serial_config = EngineConfig(DenseCacheConfig())
        base_opts = GenerationOptions(eos_token_id=-1, stop_on_eos=False)

        cont_gen = generate(
            continuous_config,
            model_config,
            device,
            sequences,
            budgets,
            options=base_opts,
        )
        serial_gen = generate(
            serial_config,
            model_config,
            device,
            sequences,
            budgets,
            options=base_opts,
        )
        assert [s.token_ids for s in cont_gen.sequences] == [
            s.token_ids for s in serial_gen.sequences
        ]

        # 2. 队列调度引擎对比：固定批次 (Fixed, 容量 2)、连续批次 (Continuous, 容量 2)
        #    与串行 (Serialized, 容量 1)
        requests = make_requests(sequences, budgets)
        fixed = run_scheduler(
            EngineConfig(
                DenseCacheConfig(),
                batching_method=BatchingMethod.FIXED,
                scheduler_config=SchedulerConfig(max_running_requests=2),
            ),
            model_config,
            device,
            requests,
            -1,
            stop_on_eos=False,
        )
        continuous = run_scheduler(
            EngineConfig(
                DenseCacheConfig(),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(max_running_requests=2),
            ),
            model_config,
            device,
            requests,
            -1,
            stop_on_eos=False,
        )
        serialized = run_scheduler(
            EngineConfig(
                DenseCacheConfig(),
                batching_method=BatchingMethod.NONE,
                scheduler_config=SchedulerConfig(max_running_requests=1),
            ),
            model_config,
            device,
            requests,
            -1,
            stop_on_eos=False,
        )

        assert [s.token_ids for s in fixed.sequences] == [
            s.token_ids for s in serialized.sequences
        ]
        assert [s.token_ids for s in continuous.sequences] == [
            s.token_ids for s in serialized.sequences
        ]

        # 3. 动态退场与 batch slot 插队轨迹 (Dynamic Admission Trace)：
        #    Req 0 完成后 Req 2 动态插队，随后 Req 3 插队
        prefill_admissions = [
            list(e.admitted_request_ids)
            for e in continuous.events
            if e.phase == SchedulePhase.PREFILL
        ]
        assert prefill_admissions[0] == [0, 1]
        assert prefill_admissions[1] == [2]
        assert prefill_admissions[2] == [3]

        # 4. batch slot 有效利用率优势对比
        assert continuous.batch_info.slot_utilization > fixed.batch_info.slot_utilization

        # 5. 请求时序指标逻辑自洽性校验：
        #    queue_ms >= 0, prefill_ms >= 0, ttft_ms == queue_ms + prefill_ms,
        #    end_to_end_ms >= ttft_ms
        assert all(
            rm.queue_ms >= 0
            and rm.prefill_ms >= 0
            and abs(rm.queue_ms + rm.prefill_ms - rm.ttft_ms) < 1e-9
            and rm.end_to_end_ms >= rm.ttft_ms
            for rm in continuous.request_metrics
        )

        # 6. 错峰到达时序门禁 (Staggered Arrival Timeline)
        staggered_requests = make_requests(
            sequences[:2], [4, 2], arrival_times_ms=[0.0, 5.0]
        )
        staggered = run_scheduler(
            EngineConfig(
                DenseCacheConfig(),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(max_running_requests=2),
            ),
            model_config,
            device,
            staggered_requests,
            -1,
            stop_on_eos=False,
        )
        assert [len(s.token_ids) for s in staggered.sequences] == [4, 2]
        assert staggered.request_metrics[1].admitted_ms >= 5.0

        # 7. FCFS 高并发排队保序 (FIFO Queue Ordering under Concurrency Limit)
        same_arrival_requests = make_requests([sequences[0]] * 12, 1)
        same_arrival = run_scheduler(
            EngineConfig(
                DenseCacheConfig(),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(max_running_requests=3),
            ),
            model_config,
            device,
            same_arrival_requests,
            -1,
            stop_on_eos=False,
        )
        flattened_admissions = [
            request_idx
            for event in same_arrival.events
            for request_idx in event.admitted_request_ids
        ]
        assert flattened_admissions == list(range(12))

    print("Continuous Batching 动态加入退出、FCFS 与输出一致性检查通过")
    print("固定批次、Continuous Batching 与串行单请求输出一致")


def check_paged_kv_cache(model_config: ModelConfig):
    """验证 Paged KV Cache 的 physical block pool 跨界读写/释放复用与 Continuous Batching
    端到端一致性。"""
    device = torch.device("cpu")
    block_size = 4
    with ensure_resource_pool() as pool:
        model = pool.acquire_model(model_config, device)
        # num_blocks=4: 1 个 null block (0) + 3 个可分配 physical block (1, 2, 3)
        manager = KVCacheManager(block_size=block_size, num_blocks=4)
        runner = ModelRunner(model_config, device, block_size)
        runner.initialize_input_batch(max_blocks_per_req=3, max_num_tokens=12)
        runner.initialize_kv_cache(num_blocks=4)

        # 1. Prefill 跨界分配与层内就地写池还原（6 个 token，block_size=4 -> 2 个 physical
        #    block）
        prompt_0 = [3, 5, 7, 9, 11, 13]
        _, expected_layers = dense_eager_forward(
            model, torch.tensor([prompt_0], dtype=torch.long, device=device)
        )

        old_block_ids = manager.allocate_slots(0, len(prompt_0))
        assert old_block_ids is not None
        assert len(old_block_ids) == 2
        assert manager.num_used_blocks * block_size == 8
        runner.execute_model(
            [SeqInput(0, prompt_0, 0)],
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=[(0, old_block_ids)]
            ),
        )

        for layer_idx, (exp_key, exp_val) in enumerate(expected_layers):
            # Test-only 自检：穿透 Runner 私有物理池核验落盘 K/V
            key_pool, val_pool = runner._require_block_cache().kv_pools[layer_idx]
            gathered_k = (
                torch.cat([key_pool[b] for b in old_block_ids], dim=0)[:6]
                .transpose(0, 1)
                .unsqueeze(0)
            )
            gathered_v = (
                torch.cat([val_pool[b] for b in old_block_ids], dim=0)[:6]
                .transpose(0, 1)
                .unsqueeze(0)
            )
            torch.testing.assert_close(gathered_k, exp_key, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(gathered_v, exp_val, atol=1e-5, rtol=1e-5)

        # 2. Decode 单步追加寻址与就地写池（位置 6 -> 写入第 2 个 physical block
        #    的 offset 2，未跨块返回 ()）
        assert manager.allocate_slots(0, 1) == ()
        assert len(manager.block_table(0)) == 2
        decode_seq = [SeqInput(0, (7,), 6)]
        decode_inputs = runner.input_batch.prepare_step(decode_seq)
        assert decode_inputs.input_ids.tolist() == [7]
        assert decode_inputs.position_ids.tolist() == [6]
        assert decode_inputs.raw_attn_metadata.slot_mapping.tolist() == [
            old_block_ids[1] * block_size + 2
        ]
        assert decode_inputs.raw_attn_metadata.context_lens.tolist() == [7]
        runner.execute_model(decode_seq)

        # 3. 释放请求 0 并验证 free block queue 的 FIFO 复用与脏尾部隔离
        manager.free(0)
        assert manager.num_used_blocks == 0
        assert manager.stats.block_release_count == 2
        # 逆序释放（尾块先入队）后 free block queue 为 [3, 2, 1]；
        # 先分配 1 块给占位请求 99 消费冷块 3，再为请求 1 分配 2 token 复用请求 0 尾块
        assert manager.allocate_slots(99, 2) == (3,)
        assert manager.block_table(99) == [3]
        reused_blocks = manager.allocate_slots(1, 2)
        assert reused_blocks == (old_block_ids[-1],)
        assert manager.stats.block_reuse_count == 1

        short_prompt = [17, 19]
        _, short_layers = dense_eager_forward(
            model, torch.tensor([short_prompt], dtype=torch.long, device=device)
        )
        runner.execute_model(
            [SeqInput(0, short_prompt, 0)],
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=[(0, reused_blocks)],
                retired_batch_slots=[0],
            ),
        )
        for layer_idx, (exp_key, exp_val) in enumerate(short_layers):
            # Test-only 自检：穿透 Runner 私有物理池核验落盘 K/V
            key_pool, val_pool = runner._require_block_cache().kv_pools[layer_idx]
            b0 = manager.block_table(1)[0]
            torch.testing.assert_close(
                key_pool[b0, :2].transpose(0, 1).unsqueeze(0),
                exp_key,
                atol=1e-5,
                rtol=1e-5,
            )
            torch.testing.assert_close(
                val_pool[b0, :2].transpose(0, 1).unsqueeze(0),
                exp_val,
                atol=1e-5,
                rtol=1e-5,
            )
        runner.close()

        # 4. Dense 与 Paged Continuous Batching 端到端对齐与块复用指标验证
        sequences = [
            [3, 5, 7],
            [11, 13, 17, 19, 23, 29],
            [31, 37],
            [41, 43, 47, 53, 59],
        ]
        budgets = [5, 2, 4, 3]
        arrivals = [0.0, 0.0, 0.1, 0.2]
        requests = make_requests(sequences, budgets, arrivals)
        dense = run_scheduler(
            EngineConfig(
                DenseCacheConfig(),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(max_running_requests=2),
            ),
            model_config,
            device,
            requests,
            -1,
            stop_on_eos=False,
        )
        paged = run_scheduler(
            EngineConfig(
                PagedCacheConfig(block_size=block_size),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(max_running_requests=2),
            ),
            model_config,
            device,
            requests,
            -1,
            stop_on_eos=False,
        )
        paged_gen = generate(
            EngineConfig(
                PagedCacheConfig(block_size=block_size),
                batching_method=BatchingMethod.CONTINUOUS,
            ),
            model_config,
            device,
            sequences,
            budgets,
            options=GenerationOptions(eos_token_id=-1, stop_on_eos=False),
        )

        assert [s.token_ids for s in dense.sequences] == [
            s.token_ids for s in paged.sequences
        ]
        assert [s.token_ids for s in dense.sequences] == [
            s.token_ids for s in paged_gen.sequences
        ]
        assert paged.memory.kv_cache.paged_cache is not None
        assert paged.memory.kv_cache.paged_cache.block_reuse_count > 0
        assert paged.memory.kv_cache.paged_cache.peak_used_blocks > 0
        assert dense.memory.kv_cache.accessed_kv_cache_tokens > 0
        assert paged.memory.kv_cache.accessed_kv_cache_tokens > 0
        admissions = [
            request_idx
            for event in paged.events
            for request_idx in event.admitted_request_ids
        ]
        assert admissions == [0, 1, 2, 3]

    print("Physical block 跨界写入、读取、释放和复用检查通过")
    print("Dense 与 Paged Continuous Batching 输出一致")


def _num_padded_prompt_tokens(events: Sequence[ScheduleEvent]) -> int:
    return sum(e.num_scheduled_tokens for e in events if e.phase is SchedulePhase.PREFILL)


def check_token_budget_scheduling(model_config: ModelConfig):
    """验证 token-budget 调度：与 prefill-first 逐请求输出一致，Prefill burst 被预算拆分并
    由 decode protection 隔开。"""
    device = torch.device("cpu")
    token_budget = 6
    sequences = [
        [3, 5, 7],
        [11, 13, 17, 19],
        [23, 29, 31, 37, 41, 43],
        [47, 53],
        [59, 61, 67, 71, 73],
    ]
    requests = make_requests(sequences, [5, 5, 1, 1, 3], [0.0, 0.0, 0.1, 0.1, 0.1])
    base_config = EngineConfig(
        PagedCacheConfig(block_size=4),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=4),
    )
    with ensure_resource_pool():
        prefill_first = run_scheduler(
            base_config,
            model_config,
            device,
            requests,
            -1,
            stop_on_eos=False,
        )
        token_budget_run = run_scheduler(
            dataclasses.replace(
                base_config,
                scheduler_config=dataclasses.replace(
                    base_config.scheduler_config,
                    batching_policy=TokenBudgetConfig(token_budget),
                ),
            ),
            model_config,
            device,
            requests,
            -1,
            stop_on_eos=False,
        )

    assert [s.token_ids for s in token_budget_run.sequences] == [
        s.token_ids for s in prefill_first.sequences
    ]
    assert prefill_first.schedule_metrics.max_consecutive_prefill_steps > 1
    assert token_budget_run.schedule_metrics.max_consecutive_prefill_steps == 1
    assert (
        token_budget_run.schedule_metrics.num_oversize_prefill_steps == 0
    )  # 本负载不触发 oversize prefill
    budget_prefills = [
        e for e in token_budget_run.events if e.phase is SchedulePhase.PREFILL
    ]
    assert all(e.num_scheduled_tokens <= token_budget for e in budget_prefills)
    assert _num_padded_prompt_tokens(
        token_budget_run.events
    ) <= _num_padded_prompt_tokens(prefill_first.events)
    paged_profile = token_budget_run.memory.kv_cache.paged_cache
    assert paged_profile is not None and paged_profile.block_reuse_count > 0

    print(
        "token-budget 调度：预算拆分、decode protection 与 prefill-first 输出一致性检查通过"
    )


def check_chunked_prefill_scheduling(model_config: ModelConfig):
    """验证 chunked-prefill 调度：长 Prompt 被硬预算切成多个 chunk，与 prefill-first 逐请
    求输出一致。"""
    device = torch.device("cpu")
    token_budget = 6
    sequences = [
        [3, 5, 7],
        [11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59],
        [61, 67, 71, 73, 79],
        [2, 4],
    ]
    requests = make_requests(sequences, [6, 4, 3, 2], [0.0, 0.0, 0.1, 0.1])
    base_config = EngineConfig(
        PagedCacheConfig(block_size=4),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=3),
    )
    with ensure_resource_pool():
        prefill_first = run_scheduler(
            base_config,
            model_config,
            device,
            requests,
            -1,
            stop_on_eos=False,
        )
        chunked = run_scheduler(
            dataclasses.replace(
                base_config,
                scheduler_config=dataclasses.replace(
                    base_config.scheduler_config,
                    batching_policy=ChunkedPrefillConfig(token_budget),
                ),
            ),
            model_config,
            device,
            requests,
            -1,
            stop_on_eos=False,
        )

    assert [s.token_ids for s in chunked.sequences] == [
        s.token_ids for s in prefill_first.sequences
    ]
    metrics = chunked.schedule_metrics
    assert (
        metrics.max_prefill_step_tokens
        <= token_budget
        < prefill_first.schedule_metrics.max_prefill_step_tokens
    )
    assert metrics.num_oversize_prefill_steps == 0
    assert metrics.num_prefill_chunks > len(
        requests
    )  # 13-token Prompt 无法在 6 token 预算内一步写满
    # 每个请求恰入场一次；在途请求存在时不出现连续两步 PREFILL
    assert sorted(i for e in chunked.events for i in e.admitted_request_ids) == list(
        range(len(requests))
    )
    for prev, curr in zip(chunked.events, chunked.events[1:]):
        if prev.phase is SchedulePhase.PREFILL and curr.phase is SchedulePhase.PREFILL:
            assert prev.num_generated_tokens == len(prev.finished_request_ids)

    print("chunked-prefill 调度：Prompt 分块、硬预算与 prefill-first 输出一致性检查通过")


def check_ragged_batch_scheduling(model_config: ModelConfig):
    """验证 ragged-batch（统一 Token-Budget 混批）：P+D 同一步混批、零 Padding 计费与输出
    完全一致。"""
    device = torch.device("cpu")
    token_budget = 6
    sequences = [
        [3, 5, 7],
        [11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59],
        [61, 67, 71, 73, 79],
        [2, 4],
    ]
    requests = make_requests(sequences, [6, 4, 3, 2], [0.0, 0.0, 0.1, 0.1])
    base_config = EngineConfig(
        PagedCacheConfig(block_size=4),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=3),
    )
    with ensure_resource_pool():
        prefill_first = run_scheduler(
            base_config,
            model_config,
            device,
            requests,
            -1,
            stop_on_eos=False,
            logits_capture="first-token",
        )
        ragged = run_scheduler(
            dataclasses.replace(
                base_config,
                scheduler_config=dataclasses.replace(
                    base_config.scheduler_config,
                    batching_policy=RaggedBatchConfig(token_budget),
                ),
            ),
            model_config,
            device,
            requests,
            -1,
            stop_on_eos=False,
            logits_capture="first-token",
        )

    assert [s.token_ids for s in ragged.sequences] == [
        s.token_ids for s in prefill_first.sequences
    ]
    assert prefill_first.first_token_logits is not None
    assert ragged.first_token_logits is not None
    for ref_logits, cand_logits in zip(
        prefill_first.first_token_logits, ragged.first_token_logits
    ):
        assert torch.allclose(ref_logits, cand_logits, atol=1e-4)

    metrics = ragged.schedule_metrics
    assert metrics.num_mixed_steps > 0
    assert metrics.max_prefill_step_tokens <= token_budget
    assert metrics.num_oversize_prefill_steps == 0
    assert abs(ragged.batch_info.padding_efficiency - 1.0) < 1e-12
    assert sorted(i for e in ragged.events for i in e.admitted_request_ids) == list(
        range(len(requests))
    )

    print(
        "ragged-batch 调度：P+D 混批、零 Padding 计费与 prefill-first 输出一致性检查通过"
    )


def check_prefix_caching(model_config: ModelConfig):
    """单组 4 请求复合自检：冷启动、整块 Prompt 保留末块、受限池惰性 LRU 淘汰与根块存活重
    命中。"""
    device = torch.device("cpu")
    prefix = [3, 5, 7, 11, 13, 17, 19, 23]  # 2 个满块：A0=[3,5,7,11], A1=[13,17,19,23]
    requests = make_requests(
        [
            [*prefix, 29, 31],  # Req 0: 冷启动写满 A0、A1 -> 命中 0
            prefix,  # Req 1: 完全相同整块 Prompt -> 保留末块算 logits，命中 4 并刷新 A0 LRU 次序
            [
                47,
                53,
                59,
                61,
                67,
                71,
                73,
                79,
                83,
            ],  # Req 2: 占 3 块触发淘汰旧块 A1，A0 留存 -> 命中 0
            [
                *prefix,
                89,
            ],  # Req 3: 命中存活根块 A0（4 Token），重算已淘汰的 A1 并再次触发淘汰
        ],
        [2, 2, 1, 1],
    )
    with ensure_resource_pool():
        for policy in (PrefillFirstConfig(), ChunkedPrefillConfig(4)):
            # num_blocks=5（1 个 null block + 4 个可分配块）：
            # 恰好逼出局部 LRU 淘汰且不耗尽活跃块
            config = EngineConfig(
                PagedCacheConfig(block_size=4, num_blocks=5),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(
                    max_running_requests=1, batching_policy=policy
                ),
            )
            disabled = run_scheduler(
                config,
                model_config,
                device,
                requests,
                -1,
                stop_on_eos=False,
                logits_capture="first-token",
            )
            enabled = run_scheduler(
                dataclasses.replace(
                    config,
                    kv_cache_config=PagedCacheConfig(
                        block_size=4, num_blocks=5, is_prefix_caching_enabled=True
                    ),
                ),
                model_config,
                device,
                requests,
                -1,
                stop_on_eos=False,
                logits_capture="first-token",
            )

            assert [s.token_ids for s in enabled.sequences] == [
                s.token_ids for s in disabled.sequences
            ]
            assert disabled.first_token_logits is not None
            assert enabled.first_token_logits is not None
            for ref_logits, cand_logits in zip(
                disabled.first_token_logits, enabled.first_token_logits
            ):
                assert torch.allclose(ref_logits, cand_logits, atol=1e-4)
            assert [s.initial_prefix_cache_hit_tokens for s in enabled.sequences] == [
                0,
                4,
                0,
                4,
            ]
            assert _num_padded_prompt_tokens(enabled.events) < _num_padded_prompt_tokens(
                disabled.events
            )
            profile = enabled.memory.kv_cache.paged_cache
            assert (
                profile is not None
                and profile.initial_prefix_cache_hit_tokens == 8
                and profile.prefix_cache_block_eviction_count == 2
            )

    print("prefix caching：前缀命中、末块保留、LRU 淘汰与输出一致性检查通过")


def check_speculative_decoding(model_config: ModelConfig):
    """Greedy Speculative Decoding 快速自检：同构 100% 接受 + 异构混批回滚与输出一致。"""
    device = torch.device("cpu")
    with ensure_resource_pool(), tempfile.TemporaryDirectory() as tmp_dir:
        target_vocab_size = model_config.vocab_size
        torch.manual_seed(17)
        draft_config = Qwen3Config(
            vocab_size=target_vocab_size,
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            torch_dtype="float32",
            tie_word_embeddings=False,
        )
        draft_config.validate()
        het_draft = Qwen3ForCausalLM(draft_config).eval()
        gen = torch.Generator().manual_seed(1701)
        het_draft.lm_head.weight = torch.nn.Parameter(
            torch.randn(het_draft.lm_head.weight.shape, generator=gen)
        )
        het_draft_config = save_model_dir(het_draft, Path(tmp_dir) / "het_draft")

        requests = make_requests(
            [
                [2, 14, 29, 41, 55, 63, 71],  # chunked prefill 含 1-Token 末块
                [5],  # 1-Token prompt
                [12, 24, 36, 48],  # max_new_tokens=2 边界
                [3, 11, 27, 42, 7],
            ],
            [8, 6, 2, 7],
        )
        base_config = EngineConfig(
            PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=3,
                batching_policy=RaggedBatchConfig(token_budget=6),
            ),
        )
        baseline = run_scheduler(
            base_config,
            model_config,
            device,
            requests,
            -1,
            stop_on_eos=False,
            logits_capture="first-token",
        )

        for draft_cfg, expect_full_accept in (
            (model_config, True),
            (het_draft_config, False),
        ):
            spec_config = dataclasses.replace(
                base_config,
                speculative_config=SpeculativeConfig(
                    num_speculative_tokens=3,
                    model=draft_cfg.model,
                    revision=draft_cfg.revision,
                ),
            )
            spec = run_scheduler(
                spec_config,
                model_config,
                device,
                requests,
                -1,
                stop_on_eos=False,
                logits_capture="first-token",
            )
            assert [s.token_ids for s in spec.sequences] == [
                s.token_ids for s in baseline.sequences
            ]
            assert baseline.first_token_logits is not None
            assert spec.first_token_logits is not None
            for ref_logits, cand_logits in zip(
                baseline.first_token_logits, spec.first_token_logits
            ):
                assert torch.allclose(ref_logits, cand_logits, atol=1e-4)
            sm = spec.speculative_metrics
            assert sm is not None and sm.num_request_verify_events > 0
            assert sm.num_proposed_tokens > 0
            assert sm.draft_kv_cache_pool_bytes > 0
            if expect_full_accept:
                assert sm.acceptance_rate == 1.0

    print("speculative decoding：Draft 提议、块验证回滚、混批与输出一致性检查通过")


def check_kv_offloading(model_config: ModelConfig):
    """KV Cache Offloading 端到端快速自检：L1 挤出后 CPU L2 异步命中重叠与抢占后同步恢
    复。"""
    device = torch.device("cpu")
    prefix = [3, 5, 7, 11, 13, 17, 19, 23]  # block_size=4 下恰为 2 个满块

    with ensure_resource_pool():
        # 1. GPU L1 挤出 -> 并发在途下 CPU L2 跨请求命中（async_load 重叠路径）
        l2_requests = make_requests(
            [
                [*prefix, 29],
                list(range(40, 69)),  # 29 Token 占满全部 8 个可分配块，挤出 GPU L1
                [71, 72, 73],  # 先入场占位 running_queue，迫使后续请求走 async_load
                [*prefix, 67],
            ],
            [2, 1, 4, 3],
        )
        l2_base_cfg = EngineConfig(
            PagedCacheConfig(block_size=4, num_blocks=9, is_prefix_caching_enabled=True),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=2,
                batching_policy=RaggedBatchConfig(token_budget=16),
            ),
        )
        l2_ref = run_scheduler(
            l2_base_cfg,
            model_config,
            device,
            l2_requests,
            -1,
            stop_on_eos=False,
            logits_capture="all-steps",
        )
        l2_off = run_scheduler(
            dataclasses.replace(
                l2_base_cfg,
                kv_offloading_config=KVOffloadingConfig(num_cpu_blocks=12),
            ),
            model_config,
            device,
            l2_requests,
            -1,
            stop_on_eos=False,
            logits_capture="all-steps",
        )
        assert [s.token_ids for s in l2_off.sequences] == [
            s.token_ids for s in l2_ref.sequences
        ]
        assert max(all_step_logit_errors(l2_ref, l2_off).values()) <= FLOAT32_LOGITS_ATOL
        assert l2_off.sequences[3].initial_external_cache_hit_tokens == 8
        l2_om = l2_off.offloading_metrics
        assert (
            l2_om is not None
            and l2_om.initial_offload_hit_tokens == 8
            and l2_om.num_async_load_jobs >= 1
            and l2_om.num_overlapped_steps >= 1
        )

        # 2. 受限 physical block pool 真实 recompute 抢占 -> 空闲重入经 CPU L2 恢复
        #    （sync_load 快路径）
        preempt_requests = make_requests(
            [
                [3, 5, 7, 11, 13, 17, 19, 23, 29, 31],  # 10 Token = 3 块（2 满块）
                [37, 41, 43, 47, 53, 59, 61, 67, 71, 73],  # 10 Token = 3 块（2 满块）
            ],
            [8, 4],  # Req 0 需 17 Token = 5 块，抢占 Req 1 并挤出其满块后由 CPU L2 恢复
        )
        preempt_ref_cfg = EngineConfig(
            PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=2,
                batching_policy=RaggedBatchConfig(token_budget=32),
            ),
        )
        preempt_ref = run_scheduler(
            preempt_ref_cfg,
            model_config,
            device,
            preempt_requests,
            -1,
            stop_on_eos=False,
            logits_capture="all-steps",
        )
        preempt_off = run_scheduler(
            dataclasses.replace(
                preempt_ref_cfg,
                kv_cache_config=PagedCacheConfig(
                    block_size=4, num_blocks=7, is_prefix_caching_enabled=True
                ),
                kv_offloading_config=KVOffloadingConfig(num_cpu_blocks=8),
            ),
            model_config,
            device,
            preempt_requests,
            -1,
            stop_on_eos=False,
            logits_capture="all-steps",
        )
        assert [s.token_ids for s in preempt_off.sequences] == [
            s.token_ids for s in preempt_ref.sequences
        ]
        assert (
            max(all_step_logit_errors(preempt_ref, preempt_off).values())
            <= FLOAT32_LOGITS_ATOL
        )
        assert preempt_off.schedule_metrics.num_preemptions >= 1
        preempt_om = preempt_off.offloading_metrics
        assert (
            preempt_om is not None
            and preempt_om.num_stored_blocks >= 4
            and preempt_om.num_loaded_blocks >= 1
            and preempt_om.num_sync_load_jobs >= 1
        )

    print(
        "kv offloading：L2 异步命中重叠、recompute 抢占同步恢复与全步输出一致性检查通过"
    )


def run_smoke_test():
    with tempfile.TemporaryDirectory() as tmp_dir, open_resource_pool() as pool:
        model_config = save_model_dir(build_tiny_model(), Path(tmp_dir) / "tiny_model")
        model = pool.acquire_model(model_config, torch.device("cpu"))
        check_output_shape_and_tied_weights(model)
        check_causal_mask(model)
        check_kv_cache_correctness(model)
        check_fixed_batching(model_config)
        check_continuous_batching(model_config)
        check_paged_kv_cache(model_config)
        check_token_budget_scheduling(model_config)
        check_chunked_prefill_scheduling(model_config)
        check_ragged_batch_scheduling(model_config)
        check_prefix_caching(model_config)
        check_speculative_decoding(model_config)
        check_kv_offloading(model_config)


__all__ = [
    "build_tiny_model",
    "check_causal_mask",
    "check_chunked_prefill_scheduling",
    "check_continuous_batching",
    "check_fixed_batching",
    "check_kv_cache_correctness",
    "check_kv_offloading",
    "check_output_shape_and_tied_weights",
    "check_paged_kv_cache",
    "check_prefix_caching",
    "check_ragged_batch_scheduling",
    "check_speculative_decoding",
    "check_token_budget_scheduling",
    "run_smoke_test",
    "save_model_dir",
]


if __name__ == "__main__":
    run_smoke_test()
