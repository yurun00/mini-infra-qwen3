"""PagedBlockCache 与统一 PagedRunner 单元测试（CPU，tiny 模型，float32）：
验证 physical block pool 布局、统一 Paged Prefill / Chunked Prefill / Decode 层内就地写
池、
按需 lm_head 切片（logits_indices）与 Dense 参考的数值等价。
"""

import pytest
import torch

from mini_infra.core import KVCacheManager
from mini_infra.model.legacy import PastKeyValue
from mini_infra.verification.smoke import dense_eager_forward
from mini_infra.worker import (
    BlockTableUpdate,
    PagedBlockCache,
    PagedBlockPoolSpec,
    PagedKVCachePoolSpecs,
    PagedRunner,
    SeqInput,
)
from mini_infra.worker.legacy import SlotRunner, left_pad_sequences

CPU = torch.device("cpu")
BLOCK_SIZE = 4


@pytest.fixture
def model(diverse_model):
    return diverse_model


def make_paged_runner(model_config, num_blocks=16, block_size=BLOCK_SIZE) -> PagedRunner:
    runner = PagedRunner(model_config, CPU, block_size)
    runner.initialize_input_batch(
        max_blocks_per_req=num_blocks - 1,
        max_num_tokens=(num_blocks - 1) * block_size,
    )
    runner.initialize_kv_cache(num_blocks)
    return runner


def prefill_dense_reference(model, prompts: list[list[int]]) -> list[PastKeyValue]:
    input_ids, attention_mask, position_ids, _ = left_pad_sequences(prompts, 0, CPU)
    with torch.inference_mode():
        _, present = dense_eager_forward(
            model,
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
    return present


def gather_request_kv(
    runner: PagedRunner,
    layer_idx: int,
    block_table: list[int],
    length: int,
):
    """按 block table 还原单请求的 [kv_heads, length, head_dim] K/V（Test-only）。"""
    key_pool, value_pool = runner._require_block_cache().kv_pools[layer_idx]
    key = torch.cat([key_pool[b] for b in block_table], dim=0)[:length]
    value = torch.cat([value_pool[b] for b in block_table], dim=0)[:length]
    return key.transpose(0, 1), value.transpose(0, 1)


def test_pool_layout_and_byte_accounting(model):
    config = model.config
    block_cache = PagedBlockCache(
        num_layers=config.num_hidden_layers,
        num_blocks=10,
        block_size=BLOCK_SIZE,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        dtype=torch.float32,
        device=CPU,
    )

    key_pool, value_pool = block_cache.kv_pools[0]
    assert len(block_cache.kv_pools) == config.num_hidden_layers
    assert (
        tuple(key_pool.shape)
        == (10, BLOCK_SIZE, config.num_key_value_heads, config.head_dim)
        == tuple(value_pool.shape)
    )
    assert not key_pool.any() and not value_pool.any()
    expected_block_bytes = (
        2
        * config.num_hidden_layers
        * BLOCK_SIZE
        * config.num_key_value_heads
        * config.head_dim
        * 4
    )
    assert block_cache.bytes_per_block == expected_block_bytes
    assert block_cache.total_bytes == 10 * expected_block_bytes


def test_runner_owns_kv_cache_lifecycle_and_guards_uninitialized_access(
    model, diverse_model_config
):
    """PagedRunner 私有持有物理池（不暴露公开访问入口），初始化前拒绝前向，初始化返回纯元
    数据 PagedBlockPoolSpec。"""
    config = model.config
    runner = PagedRunner(diverse_model_config, CPU, BLOCK_SIZE)
    assert not hasattr(runner, "block_cache")
    assert not hasattr(runner, "kv_pools")
    seq_inputs = [SeqInput(0, [3, 5, 7], 0)]

    with pytest.raises(RuntimeError, match="initialize_input_batch"):
        runner.execute_model(
            seq_inputs,
            block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(0, [1])]),
        )

    runner.initialize_input_batch(max_blocks_per_req=9, max_num_tokens=9 * BLOCK_SIZE)
    with pytest.raises(RuntimeError, match="initialize_kv_cache"):
        runner.execute_model(
            seq_inputs,
            block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(0, [1])]),
        )

    pool_specs = runner.initialize_kv_cache(num_blocks=10)
    expected_block_bytes = (
        2
        * config.num_hidden_layers
        * BLOCK_SIZE
        * config.num_key_value_heads
        * config.head_dim
        * 4
    )
    assert isinstance(pool_specs, PagedKVCachePoolSpecs)
    assert pool_specs.draft is None
    assert pool_specs.draft_total_bytes == 0
    pool_spec = pool_specs.target
    assert isinstance(pool_spec, PagedBlockPoolSpec)
    block_cache = runner._require_block_cache()
    assert pool_spec == block_cache.spec
    assert pool_spec.num_blocks == 10
    assert pool_spec.block_size == BLOCK_SIZE
    assert pool_spec.bytes_per_block == expected_block_bytes
    assert pool_spec.total_bytes == 10 * expected_block_bytes
    assert pool_specs.total_bytes_per_block == expected_block_bytes
    assert pool_specs.total_bytes == 10 * expected_block_bytes
    assert isinstance(block_cache.kv_pools, tuple)
    assert len(block_cache.kv_pools) == config.num_hidden_layers
    assert tuple(block_cache.kv_pools[0][0].shape) == (
        10,
        BLOCK_SIZE,
        config.num_key_value_heads,
        config.head_dim,
    )


def test_paged_prefill_writes_each_request_to_its_own_blocks_in_place(
    model, diverse_model_config
):
    prompts = [
        [3, 5, 7, 9, 11, 13],
        [17, 19, 23],
    ]  # 长度 6 与 3：紧凑拼为 [1, 9] 无 Padding
    manager = KVCacheManager(BLOCK_SIZE, num_blocks=16)
    # 先让 request 5 占用一些块，保证请求的块不是从 1 开始的连续段
    assert manager.allocate_slots(5, 5) is not None
    new_blocks: list[tuple[int, tuple[int, ...]]] = []
    for request_idx, prompt in enumerate(prompts):
        allocated = manager.allocate_slots(request_idx, len(prompt))
        assert allocated is not None
        new_blocks.append((request_idx, allocated))
    runner = make_paged_runner(diverse_model_config)

    with torch.inference_mode():
        seq_inputs = [
            SeqInput(request_idx, prompt, 0) for request_idx, prompt in enumerate(prompts)
        ]
        step_inputs = runner.input_batch.prepare_step(
            seq_inputs,
            block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=new_blocks),
        )
        assert tuple(step_inputs.input_ids.shape) == (9,)
        assert step_inputs.input_ids.is_contiguous()
        assert step_inputs.raw_attn_metadata.slot_mapping.is_contiguous()
        assert step_inputs.logits_indices.tolist() == [5, 8]
        runner.execute_model(seq_inputs)

    for request_idx, prompt in enumerate(prompts):
        reference = prefill_dense_reference(model, [prompt])
        for layer_idx, (ref_key, ref_value) in enumerate(reference):
            key, value = gather_request_kv(
                runner,
                layer_idx,
                manager.block_table(request_idx),
                len(prompt),
            )
            torch.testing.assert_close(key, ref_key[0], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(value, ref_value[0], atol=1e-5, rtol=1e-5)
    # 请求 5 的块与其他请求不相交，未被写入（Test-only：穿透私有物理池检查）
    for block_id in manager.block_table(5):
        assert not runner._require_block_cache().kv_pools[0][0][block_id].any()


def test_input_batch_builds_contiguous_flat_decode_metadata(diverse_model_config):
    runner = make_paged_runner(diverse_model_config, num_blocks=16, block_size=BLOCK_SIZE)
    # 请求 A (slot 0) 位于位置 5（context 6，块 [9, 4]）；请求 B (slot 1) 位于位置 2
    # （context 3，块 [7]）
    decode_inputs = runner.input_batch.prepare_step(
        [
            SeqInput(0, (11,), 5),
            SeqInput(1, (22,), 2),
        ],
        block_table_update=BlockTableUpdate(
            new_blocks_by_batch_slot=[(0, [9, 4]), (1, [7])]
        ),
    )

    assert decode_inputs.input_ids.tolist() == [11, 22]
    assert decode_inputs.position_ids.tolist() == [5, 2]
    assert decode_inputs.logits_indices.tolist() == [0, 1]
    metadata = decode_inputs.raw_attn_metadata
    assert metadata.max_query_len == 1
    assert metadata.query_start_loc.tolist() == [0, 1, 2]
    assert metadata.slot_mapping.tolist() == [
        4 * BLOCK_SIZE + 1,
        7 * BLOCK_SIZE + 2,
    ]
    assert metadata.context_lens.tolist() == [6, 3]
    assert metadata.block_tables.tolist() == [
        [9, 4],
        [7, 0],
    ]
    assert decode_inputs.input_ids.is_contiguous()
    assert metadata.slot_mapping.is_contiguous()
    assert metadata.block_tables.stride(-1) == 1


@pytest.mark.parametrize("block_size", [1, 3, 4, 16])
def test_paged_decode_logits_match_dense_decode(model, diverse_model_config, block_size):
    """长短不一的请求混合 Prefill + Decode：逐步 Logits 与各请求独立 Dense 的最大绝对误差
    <= 1e-4，K/V 一致。"""
    prompts = [[3, 5, 7, 9, 11, 13, 15], [17, 19, 23], [29]]
    steps = 5
    manager = KVCacheManager(block_size, num_blocks=64)
    runner = make_paged_runner(diverse_model_config, num_blocks=64, block_size=block_size)
    prefill_blocks: list[tuple[int, tuple[int, ...]]] = []
    for request_idx, prompt in enumerate(prompts):
        allocated = manager.allocate_slots(request_idx, len(prompt))
        assert allocated is not None
        prefill_blocks.append((request_idx, allocated))

    with torch.inference_mode():
        runner.execute_model(
            [
                SeqInput(request_idx, prompt, 0)
                for request_idx, prompt in enumerate(prompts)
            ],
            block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=prefill_blocks),
        )

    dense_caches = [prefill_dense_reference(model, [p]) for p in prompts]
    tokens = [[(i * 13 + 2) % 90 + 1] for i in range(len(prompts))]
    lengths = [len(p) for p in prompts]

    with torch.inference_mode():
        for _ in range(steps):
            delta_by_slot = []
            for request_idx in range(len(prompts)):
                new_blks = manager.allocate_slots(request_idx, 1)
                assert new_blks is not None
                if new_blks:
                    delta_by_slot.append((request_idx, new_blks))
            decode_out = runner.execute_model(
                [
                    SeqInput(
                        request_idx,
                        (tokens[request_idx][-1],),
                        lengths[request_idx],
                    )
                    for request_idx in range(len(prompts))
                ],
                block_table_update=BlockTableUpdate(
                    new_blocks_by_batch_slot=delta_by_slot
                ),
                should_capture_logits=True,
            )
            assert decode_out.captured_logits is not None
            paged_logits = decode_out.captured_logits

            for request_idx in range(len(prompts)):
                past_len = lengths[request_idx]
                dense_logits, dense_caches[request_idx] = dense_eager_forward(
                    model,
                    torch.tensor([[tokens[request_idx][-1]]]),
                    position_ids=torch.tensor([[past_len]]),
                    past_key_values=dense_caches[request_idx],
                )
                assert (
                    paged_logits[request_idx] - dense_logits[0, -1]
                ).abs().max().item() <= 1e-4
                lengths[request_idx] += 1
                tokens[request_idx].append(int(paged_logits[request_idx].argmax()))
                assert tokens[request_idx][-1] == int(dense_logits[0, -1].argmax())

    for request_idx in range(len(prompts)):
        for layer_idx, (dense_key, dense_value) in enumerate(dense_caches[request_idx]):
            key, value = gather_request_kv(
                runner,
                layer_idx,
                manager.block_table(request_idx),
                lengths[request_idx],
            )
            torch.testing.assert_close(key, dense_key[0], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(value, dense_value[0], atol=1e-5, rtol=1e-5)


def test_paged_decode_ignores_stale_data_in_recycled_blocks(diverse_model_config):
    """释放不清零的块被新请求复用后，块内尾部残留的旧数据必须被 context_lens 屏蔽，不得污
    染新请求。"""
    block_size = 4
    manager = KVCacheManager(block_size, num_blocks=8)
    runner = make_paged_runner(diverse_model_config, num_blocks=8, block_size=block_size)

    def prefill_and_decode_once(
        target_manager: KVCacheManager,
        target_runner: PagedRunner,
        request_idx: int,
        prompt: list[int],
    ) -> torch.Tensor:
        init_blks = target_manager.allocate_slots(request_idx, len(prompt))
        assert init_blks is not None
        with torch.inference_mode():
            target_runner.execute_model(
                [SeqInput(request_idx, prompt, 0)],
                block_table_update=BlockTableUpdate(
                    new_blocks_by_batch_slot=[(request_idx, init_blks)]
                ),
            )
            delta = target_manager.allocate_slots(request_idx, 1)
            assert delta is not None
            decode_out = target_runner.execute_model(
                [SeqInput(request_idx, (7,), len(prompt))],
                block_table_update=(
                    BlockTableUpdate(new_blocks_by_batch_slot=[(request_idx, delta)])
                    if delta
                    else None
                ),
                should_capture_logits=True,
            )
            assert decode_out.captured_logits is not None
            return decode_out.captured_logits

    prefill_and_decode_once(manager, runner, 0, [3, 5, 7, 9, 11, 13, 15])
    manager.free(0)
    runner.retire_batch_slots([0])
    recycled = prefill_and_decode_once(manager, runner, 1, [17, 19])

    fresh_runner = make_paged_runner(
        diverse_model_config, num_blocks=8, block_size=block_size
    )
    fresh = KVCacheManager(block_size, num_blocks=8)
    expected = prefill_and_decode_once(fresh, fresh_runner, 1, [17, 19])

    torch.testing.assert_close(recycled, expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("block_size", [1, 3, 4, 16])
def test_chunked_prefill_matches_one_shot_prefill_kv_and_skips_intermediate_lm_head(
    model, diverse_model_config, block_size
):
    """分轮 chunk Prefill（同批各行 start 不同）后，K/V 与整段 Prefill 一致，中间 chunk 跳
    过 lm_head。"""
    prompts = [
        [(j * 5 + 3) % 80 + 1 for j in range(11)],
        [(j * 7 + 2) % 80 + 1 for j in range(6)],
    ]
    # 第 1 轮全是中间 chunk（num_sampled_tokens 全 0 -> next_tokens 为空，完全跳过
    # lm_head）
    rounds = [[(0, 0, 5), (1, 0, 2)], [(0, 5, 8), (1, 2, 6)], [(0, 8, 11)]]
    manager = KVCacheManager(block_size, num_blocks=64)
    runner = make_paged_runner(diverse_model_config, num_blocks=64, block_size=block_size)
    first_tokens: dict[int, int] = {}

    with torch.inference_mode():
        for round_idx, chunks in enumerate(rounds):
            delta_by_slot = []
            for request_idx, start, end in chunks:
                new_blks = manager.allocate_slots(request_idx, end - start)
                assert new_blks is not None
                if new_blks:
                    delta_by_slot.append((request_idx, new_blks))
            is_last_flags = [
                end == len(prompts[request_idx]) for request_idx, _, end in chunks
            ]
            seq_inputs = [
                SeqInput(
                    request_idx,
                    prompts[request_idx][start:end],
                    start,
                    num_sampled_tokens=1 if is_last else 0,
                )
                for (request_idx, start, end), is_last in zip(chunks, is_last_flags)
            ]
            step_out = runner.execute_model(
                seq_inputs,
                block_table_update=BlockTableUpdate(
                    new_blocks_by_batch_slot=delta_by_slot
                ),
                should_capture_logits=True,
            )
            if round_idx == 0:
                assert (
                    runner.input_batch.prepare_step(seq_inputs).logits_indices.numel()
                    == 0
                )
            if round_idx == 0:
                assert step_out.next_tokens == []
                assert step_out.captured_logits is not None
                assert tuple(step_out.captured_logits.shape) == (
                    0,
                    model.config.vocab_size,
                )
            sampled_requests = [
                request_idx
                for (request_idx, _, _), is_last in zip(chunks, is_last_flags)
                if is_last
            ]
            for request_idx, token in zip(sampled_requests, step_out.next_tokens):
                first_tokens[request_idx] = token

    for request_idx, prompt in enumerate(prompts):
        reference = prefill_dense_reference(model, [prompt])
        input_ids, attention_mask, position_ids, _ = left_pad_sequences([prompt], 0, CPU)
        with torch.inference_mode():
            logits, _ = dense_eager_forward(
                model,
                input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
        assert first_tokens[request_idx] == int(logits[0, -1].argmax())
        for layer_idx, (ref_key, ref_value) in enumerate(reference):
            key, value = gather_request_kv(
                runner,
                layer_idx,
                manager.block_table(request_idx),
                len(prompt),
            )
            torch.testing.assert_close(key, ref_key[0], atol=1e-5, rtol=0)
            torch.testing.assert_close(value, ref_value[0], atol=1e-5, rtol=0)


def test_paged_prefill_matches_slot_runner_prefill_tokens_and_logits(
    model, diverse_model_config
):
    """全部行 start 为 0：PagedRunner 与 SlotRunner 的首 Token 及末位 Logits 误差 <=
    1e-5。"""
    prompts = [[3, 5, 7, 9, 11, 13], [17, 19, 23]]
    paged_runner = make_paged_runner(diverse_model_config)
    slot_runner = SlotRunner(model)
    block_tables = [[1, 2], [3]]

    with torch.inference_mode():
        paged_out = paged_runner.execute_model(
            [SeqInput(slot_idx, prompt, 0) for slot_idx, prompt in enumerate(prompts)],
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=list(enumerate(block_tables))
            ),
            should_capture_logits=True,
        )
        whole_out = slot_runner.run_prefill_step(prompts, should_capture_logits=True)

    assert paged_out.next_tokens == whole_out.next_tokens
    assert paged_out.captured_logits is not None and whole_out.last_logits is not None
    torch.testing.assert_close(
        paged_out.captured_logits, whole_out.last_logits, atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("block_size", [1, 3, 4, 16])
def test_mixed_prefill_chunk_and_decode_matches_dense_reference(
    model, diverse_model_config, block_size
):
    """同一步 execute_model 混批：Decode（q_len=1）+ 中间/尾部 Prefill chunk（q_len>1）与
    独立 Dense 数值等价。"""
    prompt_0 = [3, 5, 7, 9, 11]  # 已 prefill，混批步做 Decode
    prompt_1 = [
        17,
        19,
        23,
        29,
        31,
        37,
        41,
    ]  # 混批步 1 跑中间 chunk [0:4]，步 2 跑尾 chunk [4:7]
    prompt_2 = [
        43,
        47,
        53,
        59,
        61,
        67,
    ]  # 预热 chunk [0:3]，混批步 1 跑尾 chunk [3:6]，步 2 做 Decode
    prompt_3 = [71, 73]  # 已 prefill，混批步做 Decode

    manager = KVCacheManager(block_size, num_blocks=64)
    runner = make_paged_runner(diverse_model_config, num_blocks=64, block_size=block_size)

    with torch.inference_mode():
        # 预热阶段：req 0 / req 3 完成整段 Prefill，req 2 完成前半 chunk [0:3]
        blks_0 = manager.allocate_slots(0, len(prompt_0))
        blks_2 = manager.allocate_slots(2, 3)
        blks_3 = manager.allocate_slots(3, len(prompt_3))
        assert blks_0 is not None and blks_2 is not None and blks_3 is not None
        warmup_out = runner.execute_model(
            [
                SeqInput(0, prompt_0, 0, num_sampled_tokens=1),
                SeqInput(2, prompt_2[:3], 0, num_sampled_tokens=0),
                SeqInput(3, prompt_3, 0, num_sampled_tokens=1),
            ],
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=[(0, blks_0), (2, blks_2), (3, blks_3)]
            ),
        )
        tok_0, tok_3 = warmup_out.next_tokens

        # 混批步 1：req 0 (Decode) + req 1 (中间 chunk，不采样) + req 2 (尾 chunk，采样) +
        # req 3 (Decode)
        delta_1 = []
        for idx, count in ((0, 1), (1, 4), (2, 3), (3, 1)):
            allocated = manager.allocate_slots(idx, count)
            assert allocated is not None
            if allocated:
                delta_1.append((idx, allocated))
        mixed_1_inputs = [
            SeqInput(0, (tok_0,), len(prompt_0), num_sampled_tokens=1),
            SeqInput(1, prompt_1[:4], 0, num_sampled_tokens=0),
            SeqInput(2, prompt_2[3:], 3, num_sampled_tokens=1),
            SeqInput(3, (tok_3,), len(prompt_3), num_sampled_tokens=1),
        ]
        packed_1 = runner.input_batch.prepare_step(
            mixed_1_inputs,
            block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=delta_1),
        )
        assert packed_1.raw_attn_metadata.max_query_len == 4
        assert packed_1.raw_attn_metadata.query_start_loc.tolist() == [0, 1, 5, 8, 9]
        assert packed_1.logits_indices.tolist() == [0, 7, 8]
        mixed_1_out = runner.execute_model(mixed_1_inputs, should_capture_logits=True)
        assert mixed_1_out.prepare_ms >= 0.0 and mixed_1_out.model_ms >= 0.0
        assert mixed_1_out.captured_logits is not None
        assert tuple(mixed_1_out.captured_logits.shape) == (3, model.config.vocab_size)
        tok_0_step2, tok_2, tok_3_step2 = mixed_1_out.next_tokens

        # 对照独立 Dense 前向（混批步 1）
        ref_0_logits, ref_0_kv = dense_eager_forward(
            model, torch.tensor([[*prompt_0, tok_0]])
        )
        ref_2_logits, ref_2_kv = dense_eager_forward(model, torch.tensor([prompt_2]))
        ref_3_logits, ref_3_kv = dense_eager_forward(
            model, torch.tensor([[*prompt_3, tok_3]])
        )
        for sample_idx, ref_logits in enumerate(
            (ref_0_logits[0, -1], ref_2_logits[0, -1], ref_3_logits[0, -1])
        ):
            torch.testing.assert_close(
                mixed_1_out.captured_logits[sample_idx],
                ref_logits,
                atol=1e-4,
                rtol=0,
            )
            assert mixed_1_out.next_tokens[sample_idx] == int(ref_logits.argmax())

        # 混批步 2：req 1 完成尾 chunk [4:7]，同时 req 0 / req 2 / req 3 推进 Decode
        delta_2 = []
        for idx, count in ((0, 1), (1, 3), (2, 1), (3, 1)):
            allocated = manager.allocate_slots(idx, count)
            assert allocated is not None
            if allocated:
                delta_2.append((idx, allocated))
        mixed_2_out = runner.execute_model(
            [
                SeqInput(0, (tok_0_step2,), len(prompt_0) + 1, num_sampled_tokens=1),
                SeqInput(1, prompt_1[4:], 4, num_sampled_tokens=1),
                SeqInput(2, (tok_2,), len(prompt_2), num_sampled_tokens=1),
                SeqInput(3, (tok_3_step2,), len(prompt_3) + 1, num_sampled_tokens=1),
            ],
            block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=delta_2),
            should_capture_logits=True,
        )
        assert mixed_2_out.captured_logits is not None

        ref_0_logits_2, ref_0_kv_2 = dense_eager_forward(
            model,
            torch.tensor([[tok_0_step2]]),
            position_ids=torch.tensor([[len(prompt_0) + 1]]),
            past_key_values=ref_0_kv,
        )
        ref_1_logits, ref_1_kv = dense_eager_forward(model, torch.tensor([prompt_1]))
        ref_2_logits_2, ref_2_kv_2 = dense_eager_forward(
            model,
            torch.tensor([[tok_2]]),
            position_ids=torch.tensor([[len(prompt_2)]]),
            past_key_values=ref_2_kv,
        )
        ref_3_logits_2, ref_3_kv_2 = dense_eager_forward(
            model,
            torch.tensor([[tok_3_step2]]),
            position_ids=torch.tensor([[len(prompt_3) + 1]]),
            past_key_values=ref_3_kv,
        )
        for sample_idx, ref_logits in enumerate(
            (
                ref_0_logits_2[0, -1],
                ref_1_logits[0, -1],
                ref_2_logits_2[0, -1],
                ref_3_logits_2[0, -1],
            )
        ):
            torch.testing.assert_close(
                mixed_2_out.captured_logits[sample_idx],
                ref_logits,
                atol=1e-4,
                rtol=0,
            )
            assert mixed_2_out.next_tokens[sample_idx] == int(ref_logits.argmax())

    # 校验全部 4 个请求的完整物理 KV 与独立 Dense 参考严格一致
    expected_kvs = (
        (0, len(prompt_0) + 2, ref_0_kv_2),
        (1, len(prompt_1), ref_1_kv),
        (2, len(prompt_2) + 1, ref_2_kv_2),
        (3, len(prompt_3) + 2, ref_3_kv_2),
    )
    for request_idx, length, ref_kv in expected_kvs:
        for layer_idx, (ref_k, ref_v) in enumerate(ref_kv):
            key, value = gather_request_kv(
                runner, layer_idx, manager.block_table(request_idx), length
            )
            torch.testing.assert_close(key, ref_k[0], atol=1e-5, rtol=0)
            torch.testing.assert_close(value, ref_v[0], atol=1e-5, rtol=0)


def test_multi_logit_sampling_matches_dense_reference_per_position(
    model, diverse_model_config
):
    """同批混跑 num_sampled_tokens = 0 / 1 / k+1（模拟 Speculative Verify），逐位 Logits
    与独立 Dense 等价。"""
    block_size = 4
    prompt_0 = [3, 5, 7, 9, 11]
    verify_tokens_0 = [
        13,
        17,
        19,
        23,
    ]  # 模拟 1 个已接受 Token + 3 个 draft Token，4 位全采样
    prompt_1 = [29, 31, 37, 41]  # 中间 chunk，不采样
    prompt_2 = [43, 47, 53, 59, 61]  # 仅采样末尾 2 位
    prompt_3 = [67, 71]  # 常规单点采样（1 位）

    manager = KVCacheManager(block_size, num_blocks=32)
    runner = PagedRunner(diverse_model_config, CPU, block_size)
    # 故意收紧 max_num_reqs=4，使本步 num_sampled = 4 + 0 + 2 + 1 = 7 > max_num_reqs
    runner.initialize_input_batch(max_blocks_per_req=8, max_num_reqs=4, max_num_tokens=32)
    runner.initialize_kv_cache(num_blocks=32)

    with torch.inference_mode():
        prefill_blks_0 = manager.allocate_slots(0, len(prompt_0))
        assert prefill_blks_0 is not None
        runner.execute_model(
            [SeqInput(0, prompt_0, 0, num_sampled_tokens=1)],
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=[(0, prefill_blks_0)]
            ),
        )

        delta_blocks: list[tuple[int, tuple[int, ...]]] = []
        for slot_idx, count in (
            (0, len(verify_tokens_0)),
            (1, len(prompt_1)),
            (2, len(prompt_2)),
            (3, len(prompt_3)),
        ):
            allocated = manager.allocate_slots(slot_idx, count)
            assert allocated is not None
            if allocated:
                delta_blocks.append((slot_idx, allocated))

        step_out = runner.execute_model(
            [
                SeqInput(0, verify_tokens_0, len(prompt_0), num_sampled_tokens=4),
                SeqInput(1, prompt_1, 0, num_sampled_tokens=0),
                SeqInput(2, prompt_2, 0, num_sampled_tokens=2),
                SeqInput(3, prompt_3, 0, num_sampled_tokens=1),
            ],
            block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=delta_blocks),
            should_capture_logits=True,
        )
        assert step_out.captured_logits is not None
        assert step_out.captured_logits.shape == (7, model.config.vocab_size)

        ref_0_logits, _ = dense_eager_forward(
            model, torch.tensor([prompt_0 + verify_tokens_0])
        )
        ref_2_logits, _ = dense_eager_forward(model, torch.tensor([prompt_2]))
        ref_3_logits, _ = dense_eager_forward(model, torch.tensor([prompt_3]))
        expected_logits = torch.cat(
            (
                ref_0_logits[0, len(prompt_0) :],  # 4 个验证位
                ref_2_logits[0, -2:],  # 末尾 2 位
                ref_3_logits[0, -1:],  # 末位 1 位
            ),
            dim=0,
        )
        torch.testing.assert_close(
            step_out.captured_logits, expected_logits, atol=1e-4, rtol=0
        )
        assert step_out.next_tokens == expected_logits.argmax(dim=-1).tolist()


def test_runtime_outside_worker_never_touches_paged_block_cache():
    """除 ④ Worker 层外，五层运行时栈内严禁导入 PagedBlockCache 或穿透访问 Runner 私有物理
    池。"""
    import ast
    from pathlib import Path

    src_root = Path(__file__).resolve().parents[2] / "src" / "mini_infra"
    non_worker_runtime_dirs = (
        "inputs",
        "model",
        "core",
        "engine",
        "entrypoints",
        "profiling",
    )
    forbidden_attrs = frozenset({"_block_cache", "_require_block_cache", "block_cache"})
    violations: list[str] = []

    for dirname in non_worker_runtime_dirs:
        for py_path in sorted((src_root / dirname).rglob("*.py")):
            rel = py_path.relative_to(src_root)
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and any(
                    alias.name == "PagedBlockCache" for alias in node.names
                ):
                    violations.append(f"{rel}:{node.lineno} imports PagedBlockCache")
                elif isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                    violations.append(f"{rel}:{node.lineno} accesses .{node.attr}")

    assert not violations, "运行时非 Worker 层违规触碰物理块池:\n  " + "\n  ".join(
        violations
    )
