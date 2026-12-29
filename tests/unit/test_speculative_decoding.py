"""Speculative Decoding 数据面（Stage 2 worker/）单元测试（CPU 秒级）。

覆盖：
- rejection_sampler：longest_matching_prefix、greedy_rejection_sample（全接受/部分
  接受/首拒/拒绝后巧合匹配/变长 k_i 含 k=0/空 batch）、verify_flat_target_tokens 与
  extract_sampled_token_ids；
- ModelRunner.execute_model：启用 draft_tokens_by_batch_slot 时的设备端块验证、
  truncated_blocks_by_batch_slot 同步与未启用时零额外字段；
- DraftModelProposer：
  - 同构 Draft（100% 接受率，验证全接受 a==k 与 Bonus 追平）；
  - 异构 Draft（不同层数 / num_kv_heads / head_dim / hidden_size，共享同一
    KVCacheManager 与 block_table，与单步 Target 自回归逐 Token 100% 等价）；
  - Chunked Prefill（含末块长度为 1 的单 Token 尾块）、1-Token Prompt、
    max_new_tokens=1/2/3、EOS 提前截断、空 Step 0 惰性同步、以及启用 prefix caching
    时双 physical block pool 的 K/V 逐元素等价性（含 Verify 全接受结束补齐 d_{k-1}）。
"""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from mini_infra.config import (
    BatchingMethod,
    ChunkedPrefillConfig,
    DenseCacheConfig,
    EngineConfig,
    NoCacheConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    SpeculativeConfig,
    TokenBudgetConfig,
)
from mini_infra.core import (
    IterationScheduler,
    KVCacheManager,
    Request,
)
from mini_infra.engine import (
    EngineCore,
    EngineLayout,
    ScheduleResult,
    run_scheduler,
)
from mini_infra.entrypoints import GenerationOptions, generate
from mini_infra.model import ModelConfig, Qwen3Config, Qwen3ForCausalLM
from mini_infra.verification.smoke import save_model_dir
from mini_infra.worker import (
    PLACEHOLDER_TOKEN_ID,
    BlockTableUpdate,
    DraftModelProposer,
    ModelRunner,
    SeqInput,
    extract_sampled_token_ids,
    greedy_rejection_sample,
    longest_matching_prefix,
    verify_flat_target_tokens,
)

CPU = torch.device("cpu")


def _build_heterogeneous_draft_model(vocab_size: int = 97) -> Qwen3ForCausalLM:
    """构造与 diverse_model 异构（层数/KV 头数/head_dim/hidden_size 不同）的 Draft。"""
    torch.manual_seed(77)
    config = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype="float32",
        tie_word_embeddings=True,
    )
    config.validate()
    model = Qwen3ForCausalLM(config).eval()
    generator = torch.Generator().manual_seed(777)
    model.lm_head.weight = torch.nn.Parameter(
        torch.randn(model.lm_head.weight.shape, generator=generator)
    )
    return model


@torch.inference_mode()
def _greedy_reference_tokens(
    model_config: ModelConfig,
    prompt_ids: tuple[int, ...],
    max_new_tokens: int,
    *,
    eos_token_id: int | None = None,
    stop_on_eos: bool = True,
) -> list[int]:
    """使用独立单请求 ModelRunner 计算纯贪心参考输出 Token 序列。"""
    block_size = 4
    total_kv = len(prompt_ids) + max_new_tokens - 1
    num_blocks = (total_kv + block_size - 1) // block_size
    runner = ModelRunner(model_config, "cpu", block_size=block_size)
    try:
        runner.initialize_input_batch(
            max_blocks_per_req=max(1, num_blocks),
            max_num_reqs=1,
            max_num_tokens=max(1, len(prompt_ids)),
        )
        runner.initialize_kv_cache(num_blocks + 1)

        outputs: list[int] = []
        block_ids = tuple(range(1, num_blocks + 1))
        out = runner.execute_model(
            [SeqInput(0, prompt_ids, start_pos=0, num_sampled_tokens=1)],
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=[(0, block_ids)]
            ),
        )
        tok = out.next_tokens[0]
        outputs.append(tok)
        pos = len(prompt_ids)
        while len(outputs) < max_new_tokens:
            if stop_on_eos and eos_token_id is not None and tok == eos_token_id:
                break
            out = runner.execute_model([SeqInput(0, (tok,), start_pos=pos)])
            tok = out.next_tokens[0]
            outputs.append(tok)
            pos += 1
        return outputs
    finally:
        runner.close()


def _run_stage2_speculative_loop(
    target_model_config: ModelConfig,
    draft_model_config: ModelConfig,
    requests: list[Request],
    *,
    num_speculative_tokens: int,
    block_size: int = 4,
    num_blocks: int = 64,
    token_budget: int = 16,
    max_running_requests: int = 4,
    is_prefix_caching_enabled: bool = False,
    eos_token_id: int | None = None,
    stop_on_eos: bool = True,
) -> tuple[
    dict[int, list[int]],
    int,
    int,
    ModelRunner,
    DraftModelProposer,
    KVCacheManager,
]:
    """用 Stage 1 Scheduler + Stage 2 ModelRunner & DraftModelProposer 驱动端到端闭环。"""
    from mini_infra.core import RequestState

    engine_config = EngineConfig(
        kv_cache_config=PagedCacheConfig(
            block_size=block_size,
            num_blocks=num_blocks,
            is_prefix_caching_enabled=is_prefix_caching_enabled,
        ),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=max_running_requests,
            batching_policy=RaggedBatchConfig(token_budget),
        ),
        speculative_config=SpeculativeConfig(
            num_speculative_tokens, model=draft_model_config.model
        ),
    )
    scheduler = IterationScheduler(
        engine_config,
        max_running_requests,
        num_blocks,
    )
    manager = scheduler.kv_cache_manager
    max_kv = max(req.prompt_len + req.max_new_tokens - 1 for req in requests)
    max_blocks_per_req = max(1, (max_kv + block_size - 1) // block_size)

    target_runner = ModelRunner(target_model_config, "cpu", block_size=block_size)
    target_runner.initialize_input_batch(
        max_blocks_per_req,
        max_num_reqs=max_running_requests,
        max_num_tokens=token_budget,
    )
    target_runner.initialize_kv_cache(num_blocks)

    proposer = DraftModelProposer(
        engine_config,
        draft_model_config,
        "cpu",
    )
    proposer.initialize_input_batch(
        max_blocks_per_req,
        max_num_reqs=max_running_requests,
        max_num_tokens=token_budget,
    )
    proposer.initialize_kv_cache(num_blocks)

    states = [RequestState(req) for req in requests]
    scheduler.add_requests(states)

    total_proposed = 0
    total_accepted = 0
    clock_ms = 0.0
    while scheduler.has_unfinished_requests:
        sched_out = scheduler.schedule(clock_ms)
        assert sched_out is not None
        seq_inputs: list[SeqInput] = []
        draft_tokens_by_batch_slot: dict[int, tuple[int, ...]] = {}
        sampled_items = []
        for item in sched_out.scheduled_items:
            assert item.state.batch_slot_idx is not None
            if item.scheduled_spec_token_ids:
                tokens = (
                    item.state.all_token_ids[item.start],
                    *item.scheduled_spec_token_ids,
                )
                draft_tokens_by_batch_slot[item.state.batch_slot_idx] = (
                    item.scheduled_spec_token_ids
                )
            else:
                tokens = tuple(item.state.all_token_ids[item.start : item.end])
            seq_inputs.append(
                SeqInput(
                    batch_slot_idx=item.state.batch_slot_idx,
                    token_ids=tokens,
                    start_pos=item.start,
                    num_sampled_tokens=item.num_sampled_tokens,
                )
            )
            if item.should_sample:
                sampled_items.append(item)

        block_table_update = BlockTableUpdate(
            new_blocks_by_batch_slot=sched_out.new_blocks_by_batch_slot,
            retired_batch_slots=sched_out.retired_batch_slots,
            truncated_blocks_by_batch_slot=sched_out.truncated_blocks_by_batch_slot,
        )
        step_out = target_runner.execute_model(
            seq_inputs,
            block_table_update=block_table_update,
            draft_tokens_by_batch_slot=draft_tokens_by_batch_slot,
        )
        assert step_out.sampled_token_ids is not None

        for item, seq_tokens in zip(sampled_items, step_out.sampled_token_ids):
            total_proposed += len(item.scheduled_spec_token_ids)
            total_accepted += len(seq_tokens) - 1

        max_draft_tokens_by_sampled_seq = [
            max(
                0,
                item.state.request.max_new_tokens
                - (item.state.num_output_tokens + len(seq_tokens))
                - 1,
            )
            for item, seq_tokens in zip(sampled_items, step_out.sampled_token_ids)
        ]
        proposal = proposer.propose(
            seq_inputs,
            step_out.sampled_token_ids,
            max_draft_tokens_by_sampled_seq=max_draft_tokens_by_sampled_seq,
            block_table_update=block_table_update,
            eos_token_id=eos_token_id if stop_on_eos else None,
            should_populate_prefix_cache=is_prefix_caching_enabled,
        )
        clock_ms += 1.0
        scheduler.commit_step(
            sched_out,
            step_out.sampled_token_ids,
            clock_ms=clock_ms,
            eos_token_id=eos_token_id,
            stop_on_eos=stop_on_eos,
            draft_token_ids=proposal.draft_tokens_by_sampled_seq,
        )
        if not scheduler.running_queue:
            retired = scheduler.flush_retired_batch_slots()
            if retired:
                target_runner.retire_batch_slots(retired)
                proposer.retire_batch_slots(retired)

    assert manager.num_used_blocks == 0
    outputs = {s.request.request_idx: list(s.output_token_ids) for s in states}
    return outputs, total_proposed, total_accepted, target_runner, proposer, manager


def test_rejection_sampler_core_cases_and_flat_verify() -> None:
    # 1. longest_matching_prefix
    assert longest_matching_prefix([], [5]) == 0
    assert longest_matching_prefix([1, 2, 3], [1, 2, 3, 4]) == 3
    assert longest_matching_prefix([1, 2, 3], [1, 9, 3, 4]) == 1
    assert longest_matching_prefix([1, 2, 3], [9, 2, 3, 4]) == 0

    # 2. greedy_rejection_sample（含全接受、部分接受、首拒、拒绝后巧合匹配、k_i=0）
    drafts = torch.tensor(
        [
            [10, 20, 30],  # 全接受 -> [10, 20, 30, 40], a=3
            [10, 20, 30],  # 仅接受 1 个（第 2 位虽巧合匹配 30，仍须截断）-> a=1
            [10, 20, 30],  # 首拒 -> [99, -1, -1, -1], a=0
            [10, 20, -1],  # 变长 k=2 全接受 -> [10, 20, 50, -1], a=2
            [-1, -1, -1],  # 变长 k=0（普通 Decode）-> [77, -1, -1, -1], a=0
        ],
        dtype=torch.long,
    )
    targets = torch.tensor(
        [
            [10, 20, 30, 40],
            [10, 88, 30, 40],
            [99, 20, 30, 40],
            [10, 20, 50, 99],
            [77, 88, 99, 100],
        ],
        dtype=torch.long,
    )
    num_drafts = torch.tensor([3, 3, 3, 2, 0], dtype=torch.long)
    out = greedy_rejection_sample(drafts, targets, num_drafts)
    assert out.sampled_token_ids.is_contiguous()
    assert out.num_accepted_tokens.tolist() == [3, 1, 0, 2, 0]
    p = PLACEHOLDER_TOKEN_ID
    assert out.sampled_token_ids.tolist() == [
        [10, 20, 30, 40],
        [10, 88, p, p],
        [99, p, p, p],
        [10, 20, 50, p],
        [77, p, p, p],
    ]

    # 3. K=0 与空 batch 边界
    empty_out = greedy_rejection_sample(
        torch.empty((0, 3), dtype=torch.long),
        torch.empty((0, 4), dtype=torch.long),
    )
    assert empty_out.sampled_token_ids.shape == (0, 4)
    assert empty_out.num_accepted_tokens.shape == (0,)

    zero_k = greedy_rejection_sample(
        torch.empty((2, 0), dtype=torch.long),
        torch.tensor([[5], [6]], dtype=torch.long),
    )
    assert zero_k.sampled_token_ids.tolist() == [[5], [6]]
    assert zero_k.num_accepted_tokens.tolist() == [0, 0]

    # 4. verify_flat_target_tokens + extract_sampled_token_ids 混合变长打包/解包
    flat_targets = torch.tensor([77, 10, 20, 30, 40, 10, 88, 30, 99], dtype=torch.long)
    draft_seqs: tuple[tuple[int, ...], ...] = (
        (),  # k=0 -> [77]
        (10, 20, 30),  # k=3 全接受 -> [10, 20, 30, 40]
        (10, 20),  # k=2 接受 1 -> [10, 88]
        (),  # k=0 -> [99]
    )
    flat_res = verify_flat_target_tokens(flat_targets, draft_seqs)
    sampled = extract_sampled_token_ids(flat_res)
    assert sampled == ((77,), (10, 20, 30, 40), (10, 88), (99,))
    assert tuple(len(seq_toks) - 1 for seq_toks in sampled) == (0, 3, 1, 0)

    # 全 k=0 走零 H2D 快速路径
    plain_res = verify_flat_target_tokens(
        torch.tensor([11, 22], dtype=torch.long), ((), ())
    )
    assert extract_sampled_token_ids(plain_res) == ((11,), (22,))
    assert (
        extract_sampled_token_ids(
            verify_flat_target_tokens(torch.empty((0,), dtype=torch.long), ())
        )
        == ()
    )

    with pytest.raises(ValueError, match="不一致"):
        verify_flat_target_tokens(torch.tensor([1, 2], dtype=torch.long), ((10, 20),))


def test_paged_runner_verify_and_draft_proposer_same_model_full_accept(
    diverse_model_config: ModelConfig,
) -> None:
    """Draft == Target 时所有草稿 Token 必须 100% 被接受，且输出与单步贪心严格一致。"""
    requests = [
        Request(0, (3, 11, 27, 42, 7), max_new_tokens=13),
        Request(1, (5,), max_new_tokens=9),  # 1-Token Prompt 边界
    ]
    outputs, total_proposed, total_accepted, _, _, _ = _run_stage2_speculative_loop(
        diverse_model_config,
        diverse_model_config,
        requests,
        num_speculative_tokens=4,
        block_size=4,
        num_blocks=32,
        token_budget=16,
    )
    assert total_proposed > 0
    assert total_accepted == total_proposed  # 同构模型 100% 接受！
    for req in requests:
        expected = _greedy_reference_tokens(
            diverse_model_config, req.token_ids, req.max_new_tokens
        )
        assert outputs[req.request_idx] == expected


def test_draft_proposer_heterogeneous_mixed_chunked_eos_and_budget_bounds(
    diverse_model_config: ModelConfig,
    small_draft_model_config: ModelConfig,
) -> None:
    """异构 Draft + Chunked Prefill（含 1-Token 末块）+ 紧预算混批 + max_new_tokens 边界 +
    EOS 截断：逐请求与贪心参考 100% 等价。"""
    requests = [
        # prompt_len=7, token_budget=6 -> Chunk 1 (6 Token) + 1-Token 尾块 (1 Token)!
        Request(0, (2, 14, 29, 41, 55, 63, 71), max_new_tokens=12),
        Request(1, (8, 19, 33, 47), max_new_tokens=1),
        Request(2, (12, 24, 36, 48), max_new_tokens=2),
        Request(3, (6, 18, 30), max_new_tokens=3),
        Request(4, (9,), max_new_tokens=10),
    ]
    # 选取 Request 0 参考输出的第 5 个 Token 作 EOS，验证 EOS 提前截断路径
    ref_0 = _greedy_reference_tokens(
        diverse_model_config, requests[0].token_ids, requests[0].max_new_tokens
    )
    eos_token_id = ref_0[4]

    outputs, total_proposed, total_accepted, _, _, _ = _run_stage2_speculative_loop(
        diverse_model_config,
        small_draft_model_config,
        requests,
        num_speculative_tokens=4,
        block_size=4,
        num_blocks=64,
        token_budget=6,
        max_running_requests=4,
        eos_token_id=eos_token_id,
        stop_on_eos=True,
    )
    assert total_proposed > 0
    assert 0 <= total_accepted <= total_proposed
    for req in requests:
        expected = _greedy_reference_tokens(
            diverse_model_config,
            req.token_ids,
            req.max_new_tokens,
            eos_token_id=eos_token_id,
            stop_on_eos=True,
        )
        assert outputs[req.request_idx] == expected


def test_draft_proposer_prefix_caching_dual_pool_consistency_and_preemption(
    diverse_model_config: ModelConfig,
    small_draft_model_config: ModelConfig,
) -> None:
    """Prefix Caching 启用下，共享前缀请求命中 cached block（含前序 Verify 全接受结束
    与 max_new_tokens=2 结束登记的块）后，Target 与 Draft 双池零污染、输出 100% 等价；
    同时覆盖紧缩物理池下的 recompute 抢占与资源归零。"""
    # 1. 先跑一批请求把前缀块登记进 BlockPool（含同构全接受结束与 max_new_tokens=2），
    #    再用共享相同前缀的新请求命中这些 cached block，验证 Draft 池内容完全一致！
    shared_prefix = (4, 15, 26, 37, 48, 59, 70, 81)
    # 用同构 Draft 先跑一个在块边界（prompt_len=2, max_new_tokens=3 -> cache_length=4）
    # 全接受结束的请求，专门检验 Verify 全接受结束时的 d_{k-1} prefix cache 补写！
    seq_prompt_short = (13, 25)
    ref_short = _greedy_reference_tokens(diverse_model_config, seq_prompt_short, 3)
    cached_4_prefix = (*seq_prompt_short, ref_short[0], ref_short[1])

    # 直接核验 Draft physical block pool 中已登记的 cached block K/V 与独立 Prefill 等价
    _, _, _, _, proposer_check, manager_check = _run_stage2_speculative_loop(
        diverse_model_config,
        diverse_model_config,
        [Request(0, seq_prompt_short, max_new_tokens=3)],
        num_speculative_tokens=3,
        block_size=4,
        num_blocks=16,
        token_budget=16,
        max_running_requests=1,
        is_prefix_caching_enabled=True,
    )
    from mini_infra.core.block_manager import hash_block_tokens

    cached_block_id = manager_check.block_pool.get_cached_block(
        hash_block_tokens(None, cached_4_prefix)
    )
    assert cached_block_id is not None
    ref_draft_runner = ModelRunner(diverse_model_config, "cpu", block_size=4)
    ref_draft_runner.initialize_input_batch(1, max_num_reqs=1, max_num_tokens=4)
    ref_draft_runner.initialize_kv_cache(2)
    with torch.inference_mode():
        ref_draft_runner.execute_model(
            [SeqInput(0, cached_4_prefix, start_pos=0, num_sampled_tokens=0)],
            block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(0, (1,))]),
        )
    for (k_actual, v_actual), (k_ref, v_ref) in zip(
        proposer_check.runner._require_block_cache().kv_pools,
        ref_draft_runner._require_block_cache().kv_pools,
    ):
        assert torch.allclose(k_actual[cached_block_id], k_ref[1], atol=1e-6)
        assert torch.allclose(v_actual[cached_block_id], v_ref[1], atol=1e-6)

    for draft_cfg in (diverse_model_config, small_draft_model_config):
        requests = [
            Request(0, seq_prompt_short, max_new_tokens=3),
            Request(1, (*cached_4_prefix, 61, 72), max_new_tokens=8),
            Request(2, shared_prefix, max_new_tokens=2),
            Request(3, (*shared_prefix, 88, 91), max_new_tokens=9),
            Request(4, (*shared_prefix, 17, 29), max_new_tokens=9),
        ]
        outputs, _, _, _, _, manager = _run_stage2_speculative_loop(
            diverse_model_config,
            draft_cfg,
            requests,
            num_speculative_tokens=3,
            block_size=4,
            num_blocks=40,
            token_budget=16,
            max_running_requests=2,
            is_prefix_caching_enabled=True,
        )
        assert manager.stats.initial_prefix_cache_hit_tokens > 0
        for req in requests:
            expected = _greedy_reference_tokens(
                diverse_model_config, req.token_ids, req.max_new_tokens
            )
            assert outputs[req.request_idx] == expected

    # 2. 紧缩物理池（num_blocks=8，7 个可用块）触发 recompute 抢占，双池同步恢复且等价
    preempt_requests = [
        Request(0, (1, 2, 3, 4, 5, 6), max_new_tokens=10),
        Request(1, (7, 8, 9, 10, 11, 12), max_new_tokens=10),
    ]
    outputs, _, _, _, _, manager = _run_stage2_speculative_loop(
        diverse_model_config,
        small_draft_model_config,
        preempt_requests,
        num_speculative_tokens=4,
        block_size=4,
        num_blocks=8,
        token_budget=16,
        max_running_requests=2,
        is_prefix_caching_enabled=True,
    )
    assert manager.num_used_blocks == 0
    for req in preempt_requests:
        expected = _greedy_reference_tokens(
            diverse_model_config, req.token_ids, req.max_new_tokens
        )
        assert outputs[req.request_idx] == expected


def test_draft_proposer_validation_and_empty_step0_sync(
    diverse_model_config: ModelConfig,
) -> None:
    proposer = DraftModelProposer(
        EngineConfig(
            kv_cache_config=PagedCacheConfig(block_size=4),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(batching_policy=RaggedBatchConfig(8)),
            speculative_config=SpeculativeConfig(
                num_speculative_tokens=3, model=diverse_model_config.model
            ),
        ),
        diverse_model_config,
        "cpu",
    )
    proposer.initialize_input_batch(
        max_blocks_per_req=4, max_num_reqs=2, max_num_tokens=8
    )
    proposer.initialize_kv_cache(num_blocks=16)

    # 无待提议序列且未启用 prefix caching 时走空 Step 0：num_forward_steps=0，但仍同步
    # block table
    out = proposer.propose(
        [SeqInput(0, (1, 2, 3), start_pos=0, num_sampled_tokens=1)],
        sampled_token_ids_by_sampled_seq=((10,),),
        max_draft_tokens_by_sampled_seq=(0,),
        block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(0, (1,))]),
        should_populate_prefix_cache=False,
    )
    assert out.draft_tokens_by_sampled_seq == ((),)
    assert out.num_forward_steps == 0
    assert out.draft_model_ms == 0.0
    assert out.draft_prepare_ms == 0.0

    # 紧接着复用同一槽位做有效提议（依赖上一步惰性同步的块 1）：必须正常工作
    out2 = proposer.propose(
        [SeqInput(0, (10,), start_pos=3, num_sampled_tokens=1)],
        sampled_token_ids_by_sampled_seq=((20,),),
        max_draft_tokens_by_sampled_seq=(2,),
        block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(0, (2,))]),
    )
    assert len(out2.draft_tokens_by_sampled_seq) == 1
    assert len(out2.draft_tokens_by_sampled_seq[0]) == 2
    assert out2.num_forward_steps == 2

    with pytest.raises(ValueError, match="长度须与待采样序列数一致"):
        proposer.propose(
            [SeqInput(0, (1,), start_pos=0, num_sampled_tokens=1)],
            sampled_token_ids_by_sampled_seq=(),
            max_draft_tokens_by_sampled_seq=(),
        )


def test_engine_config_speculative_validation_and_pairing(
    diverse_model: Qwen3ForCausalLM,
    diverse_model_config,
    tmp_path,
) -> None:
    from mini_infra.verification.smoke import save_model_dir

    base = EngineConfig(
        kv_cache_config=PagedCacheConfig(block_size=4),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=4,
            batching_policy=RaggedBatchConfig(token_budget=16),
        ),
    )
    assert "speculative" not in str(base)

    spec_cfg = replace(
        base,
        speculative_config=SpeculativeConfig(
            num_speculative_tokens=4, model=diverse_model_config.model
        ),
    )
    assert f"speculative(draft-model,model={diverse_model_config.model},k=4)" in str(
        spec_cfg
    )

    # 非 paged / 非 continuous / 非 ragged-batch 必须在构造期即拒绝
    for overrides, match in (
        ({"kv_cache_config": NoCacheConfig()}, "依赖 KV Cache"),
        ({"kv_cache_config": DenseCacheConfig()}, "仅支持 paged-kv-cache"),
        ({"batching_method": BatchingMethod.FIXED}, "仅支持 continuous-batching"),
        (
            {
                "scheduler_config": replace(
                    spec_cfg.scheduler_config, batching_policy=PrefillFirstConfig()
                )
            },
            "仅支持 ragged-batch",
        ),
        (
            {
                "scheduler_config": replace(
                    spec_cfg.scheduler_config,
                    batching_policy=TokenBudgetConfig(token_budget=16),
                )
            },
            "仅支持 ragged-batch",
        ),
        (
            {
                "scheduler_config": replace(
                    spec_cfg.scheduler_config,
                    batching_policy=ChunkedPrefillConfig(token_budget=16),
                )
            },
            "仅支持 ragged-batch",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            replace(spec_cfg, **overrides)

    # 启用 speculative_config 但未绑定 model 时在运行入口（Worker）立即报错
    unbound_spec_cfg = replace(base, speculative_config=SpeculativeConfig(4))
    assert "speculative(draft-model,k=4)" in str(unbound_spec_cfg)
    with pytest.raises(ValueError, match="speculative_config.model"):
        generate(
            unbound_spec_cfg,
            diverse_model_config,
            "cpu",
            [[1, 2, 3]],
            max_new_tokens=4,
        )
    with pytest.raises(ValueError, match="speculative_config.model"):
        run_scheduler(
            unbound_spec_cfg,
            diverse_model_config,
            "cpu",
            [Request(0, (1, 2, 3), max_new_tokens=4)],
        )

    # vocab_size 不一致必须在 EngineCore 初始化阶段报错
    bad_draft = _build_heterogeneous_draft_model(
        vocab_size=diverse_model.config.vocab_size + 5
    )
    bad_draft.config = Qwen3Config(
        **{**bad_draft.config.__dict__, "tie_word_embeddings": False}
    )
    bad_draft_cfg = save_model_dir(bad_draft, tmp_path / "bad_draft")
    with pytest.raises(ValueError, match="vocab_size"):
        EngineCore(
            engine_config=EngineConfig(
                kv_cache_config=PagedCacheConfig(block_size=4),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=spec_cfg.scheduler_config,
                speculative_config=SpeculativeConfig(
                    num_speculative_tokens=3, model=bad_draft_cfg.model
                ),
            ),
            model_config=diverse_model_config,
            device="cpu",
            layout=EngineLayout(
                num_blocks=16,
                max_blocks_per_req=4,
                max_running_requests=2,
            ),
        )


def test_engine_core_and_generate_speculative_e2e_parity_and_metrics(
    diverse_model: Qwen3ForCausalLM,
    diverse_model_config,
    small_draft_model_config,
) -> None:
    """端到端 generate() / EngineCore：验证同构 100% 接受、异构混批/Chunked/EOS/
    first_token_logits 偏移精确定位、SpeculativeMetrics 统计守恒、双池显存计量与同步步进
    逻辑时钟对齐。"""
    from mini_infra.worker import open_resource_pool

    prompts = [
        [2, 14, 29, 41, 55, 63, 71],  # prompt_len=7, token_budget=6 -> 1-Token 尾块
        [8, 19, 33, 47],  # max_new_tokens=1
        [12, 24, 36, 48],  # max_new_tokens=2
        [6, 18, 30],  # max_new_tokens=3
        [3, 11, 27, 42, 7],  # max_new_tokens=13
    ]
    budgets = [12, 1, 2, 3, 13]

    base_cfg = EngineConfig(
        kv_cache_config=PagedCacheConfig(block_size=4, is_prefix_caching_enabled=True),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=3,
            batching_policy=RaggedBatchConfig(token_budget=6),
        ),
    )
    ref_0 = _greedy_reference_tokens(diverse_model_config, tuple(prompts[0]), budgets[0])
    eos_token_id = ref_0[5]

    with open_resource_pool():
        gen_opts = GenerationOptions(
            eos_token_id=eos_token_id,
            stop_on_eos=True,
            logits_capture="first-token",
        )
        baseline = generate(
            base_cfg,
            diverse_model_config,
            "cpu",
            prompts,
            budgets,
            options=gen_opts,
        )
        assert isinstance(baseline, ScheduleResult)
        assert baseline.speculative_metrics is None
        assert baseline.first_token_logits is not None

        # 1. 同构模型：100% 接受率 + 输出与 first_token_logits 严格对齐
        same_spec_cfg = replace(
            base_cfg,
            speculative_config=SpeculativeConfig(
                num_speculative_tokens=4, model=diverse_model_config.model
            ),
        )
        same_res = generate(
            same_spec_cfg,
            diverse_model_config,
            "cpu",
            prompts,
            budgets,
            options=gen_opts,
        )
        assert isinstance(same_res, ScheduleResult)
        assert [s.token_ids for s in same_res.sequences] == [
            s.token_ids for s in baseline.sequences
        ]
        assert same_res.first_token_logits is not None
        for actual_l, ref_l in zip(
            same_res.first_token_logits, baseline.first_token_logits
        ):
            assert torch.allclose(actual_l, ref_l, atol=1e-4)
        same_m = same_res.speculative_metrics
        assert same_m is not None
        assert same_m.num_request_verify_events > 0
        assert same_m.acceptance_rate == 1.0
        assert (
            same_m.mean_acceptance_length == 1.0 + same_m.mean_accepted_tokens_per_round
        )
        assert all(rate == 1.0 for rate in same_m.acceptance_rate_per_pos)
        assert all(event.is_all_accepted for event in same_m.request_verify_events)

        # 2. 异构模型：输出与 first_token_logits 严格对齐 + SpeculativeMetrics 全量守恒
        het_spec_cfg = replace(
            base_cfg,
            speculative_config=SpeculativeConfig(
                num_speculative_tokens=4, model=small_draft_model_config.model
            ),
        )
        het_res = generate(
            het_spec_cfg,
            diverse_model_config,
            "cpu",
            prompts,
            budgets,
            options=gen_opts,
        )
        assert isinstance(het_res, ScheduleResult)
        assert [s.token_ids for s in het_res.sequences] == [
            s.token_ids for s in baseline.sequences
        ]
        assert het_res.first_token_logits is not None
        for actual_l, ref_l in zip(
            het_res.first_token_logits, baseline.first_token_logits
        ):
            assert torch.allclose(actual_l, ref_l, atol=1e-4)

        het_m = het_res.speculative_metrics
        assert het_m is not None
        assert het_m.num_speculative_tokens == 4
        assert het_m.num_request_verify_events == len(het_m.request_verify_events) > 0
        assert het_m.num_proposed_tokens == sum(
            e.num_proposed_tokens for e in het_m.request_verify_events
        )
        assert het_m.num_accepted_tokens == sum(
            e.num_accepted_tokens for e in het_m.request_verify_events
        )
        assert sum(het_m.num_proposed_tokens_per_pos) == het_m.num_proposed_tokens
        assert sum(het_m.num_accepted_tokens_per_pos) == het_m.num_accepted_tokens
        assert het_m.num_draft_forward_steps >= het_m.num_target_verify_steps > 0
        assert het_m.draft_model_ms > 0.0
        assert het_m.draft_prepare_ms >= 0.0
        assert het_m.draft_kv_cache_pool_bytes > 0
        assert sum(e.num_generated_tokens for e in het_res.events) == sum(
            s.output_len for s in het_res.sequences
        )
        # 双物理池容量等于 Target 池 + Draft 池
        assert het_res.memory.kv_cache.paged_cache is not None
        target_pool_bytes = (
            het_res.memory.kv_cache.paged_cache.num_blocks
            * het_res.memory.kv_cache.paged_cache.bytes_per_block
        )
        assert het_res.events[0].kv_cache_pool_bytes == (
            target_pool_bytes + het_m.draft_kv_cache_pool_bytes
        )

        # 3. 逻辑时钟校验：同步步进下首步 TTFT 等于含 Target + Draft 的首步总耗时
        single_res = generate(
            het_spec_cfg,
            diverse_model_config,
            "cpu",
            [[3, 11, 27, 42]],
            max_new_tokens=6,
        )
        assert isinstance(single_res, ScheduleResult)
        assert single_res.request_metrics[0].ttft_ms == pytest.approx(
            single_res.events[0].step_ms
        )


def test_run_scheduler_speculative_preemption_and_staggered_arrivals(
    diverse_model_config,
    small_draft_model_config,
) -> None:
    """紧缩池 recompute 抢占 + 错峰到达排空再入场：run_scheduler 与基线 100% 等价。"""
    from mini_infra.worker import open_resource_pool

    requests = [
        Request(0, (1, 2, 3, 4, 5, 6), max_new_tokens=10, arrival_ms=0.0),
        Request(1, (7, 8, 9, 10, 11, 12), max_new_tokens=10, arrival_ms=0.0),
        Request(2, (1, 2, 3, 4, 19, 23), max_new_tokens=8, arrival_ms=500.0),
    ]
    base_cfg = EngineConfig(
        kv_cache_config=PagedCacheConfig(
            block_size=4, num_blocks=8, is_prefix_caching_enabled=True
        ),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=2,
            batching_policy=RaggedBatchConfig(token_budget=16),
        ),
    )
    spec_cfg = replace(
        base_cfg,
        speculative_config=SpeculativeConfig(
            num_speculative_tokens=4, model=small_draft_model_config.model
        ),
    )

    with open_resource_pool():
        baseline = run_scheduler(base_cfg, diverse_model_config, "cpu", requests)
        spec_res = run_scheduler(spec_cfg, diverse_model_config, "cpu", requests)
    assert [s.token_ids for s in spec_res.sequences] == [
        s.token_ids for s in baseline.sequences
    ]
    assert spec_res.schedule_metrics.num_preemptions > 0
    assert spec_res.speculative_metrics is not None
    assert spec_res.speculative_metrics.num_request_verify_events > 0


def test_worker_owns_drafter_lifecycle_and_validation(
    diverse_model_config: ModelConfig,
    small_draft_model_config: ModelConfig,
    tmp_path: Path,
) -> None:
    """Worker 统一托管 drafter：校验缺失 draft model、词表一致性、双池规格与草稿提议
    代理。"""
    from mini_infra.worker import KVCachePoolSpecs, Worker

    base_cfg = EngineConfig(
        kv_cache_config=PagedCacheConfig(block_size=4),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(batching_policy=RaggedBatchConfig(8)),
    )

    with pytest.raises(ValueError, match="speculative_config.model"):
        Worker(
            replace(
                base_cfg, speculative_config=SpeculativeConfig(num_speculative_tokens=2)
            ),
            diverse_model_config,
            "cpu",
        )

    bad_draft = _build_heterogeneous_draft_model(
        vocab_size=diverse_model_config.vocab_size + 3
    )
    bad_draft.config = Qwen3Config(
        **{**bad_draft.config.__dict__, "tie_word_embeddings": False}
    )
    bad_draft_cfg = save_model_dir(bad_draft, tmp_path / "bad_draft_worker")
    with pytest.raises(ValueError, match="vocab_size"):
        Worker(
            replace(
                base_cfg,
                speculative_config=SpeculativeConfig(
                    num_speculative_tokens=2, model=bad_draft_cfg.model
                ),
            ),
            diverse_model_config,
            "cpu",
        )

    plain_worker = Worker(base_cfg, diverse_model_config, "cpu")
    assert not plain_worker.has_drafter
    plain_worker.initialize_input_batch(
        max_blocks_per_req=4, max_num_reqs=1, max_num_tokens=8
    )
    plain_specs = plain_worker.initialize_kv_cache(num_blocks=8)
    assert plain_specs.draft is None
    assert plain_specs.draft_total_bytes == 0
    with pytest.raises(RuntimeError, match="未配置 drafter"):
        plain_worker.propose_draft_tokens(
            [SeqInput(0, (1, 2), start_pos=0, num_sampled_tokens=1)],
            sampled_token_ids_by_sampled_seq=((3,),),
            max_draft_tokens_by_sampled_seq=(2,),
        )
    plain_worker.close()

    worker = Worker(
        replace(
            base_cfg,
            speculative_config=SpeculativeConfig(
                num_speculative_tokens=3, model=small_draft_model_config.model
            ),
        ),
        diverse_model_config,
        "cpu",
    )
    assert worker.has_drafter
    assert worker.drafter is not None
    worker.initialize_input_batch(max_blocks_per_req=4, max_num_reqs=2, max_num_tokens=8)
    specs = worker.initialize_kv_cache(num_blocks=10)
    assert isinstance(specs, KVCachePoolSpecs)
    assert specs.draft is not None
    assert specs.draft.num_blocks == 10
    assert specs.draft_total_bytes == specs.draft.total_bytes
    assert specs.total_bytes == specs.target.total_bytes + specs.draft.total_bytes
    assert specs.total_bytes_per_block == (
        specs.target.bytes_per_block + specs.draft.bytes_per_block
    )

    update = BlockTableUpdate(new_blocks_by_batch_slot=((0, (1, 2)),))
    seq_inputs = [SeqInput(0, (1, 2, 3), start_pos=0, num_sampled_tokens=1)]
    step_out = worker.execute_model(
        seq_inputs, block_table_update=update, draft_tokens_by_batch_slot={}
    )
    assert step_out.sampled_token_ids is not None
    proposal = worker.propose_draft_tokens(
        seq_inputs,
        step_out.sampled_token_ids,
        max_draft_tokens_by_sampled_seq=(3,),
        block_table_update=update,
    )
    assert len(proposal.draft_tokens_by_sampled_seq) == 1
    assert len(proposal.draft_tokens_by_sampled_seq[0]) == 3
    worker.retire_batch_slots((0,))
    worker.clear_batch()
    worker.close()
