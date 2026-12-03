"""PagedBlockCache 与统一 PagedRunner 单元测试（CPU，tiny 模型，float32）：
验证 physical block pool 布局、统一 Paged Prefill / Chunked Prefill / Decode 层内就地写池、
按需 lm_head 切片（logits_indices）与 Dense 参考的数值等价。
"""

import pytest
import torch

from mini_infra.core import KVCacheManager
from mini_infra.model import DenseAttentionMetadata, PastKeyValue
from mini_infra.worker import PagedBlockCache, PagedRunner
from mini_infra.worker.base_runner import _left_pad_sequences
from mini_infra.worker.legacy import SlotRunner

CPU = torch.device("cpu")
BLOCK_SIZE = 4


@pytest.fixture
def model(diverse_model):
    return diverse_model


def make_block_cache(model, num_blocks=16, block_size=BLOCK_SIZE) -> PagedBlockCache:
    config = model.config
    return PagedBlockCache(
        num_layers=config.num_hidden_layers,
        num_blocks=num_blocks,
        block_size=block_size,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        dtype=torch.float32,
        device=CPU,
    )


def prefill_dense_reference(model, prompts: list[list[int]]) -> list[PastKeyValue]:
    input_ids, attention_mask, position_ids, _ = _left_pad_sequences(prompts, 0, CPU)
    with torch.inference_mode():
        _, present = model(
            input_ids,
            position_ids=position_ids,
            attn_metadata=DenseAttentionMetadata(attention_mask=attention_mask),
        )
    return present


def gather_request_kv(
    block_cache: PagedBlockCache,
    layer_idx: int,
    block_table: list[int],
    length: int,
):
    """按 block table 还原单请求的 [kv_heads, length, head_dim] K/V（Test-only）。"""
    key_pool, value_pool = block_cache.kv_pools[layer_idx]
    key = torch.cat([key_pool[b] for b in block_table], dim=0)[:length]
    value = torch.cat([value_pool[b] for b in block_table], dim=0)[:length]
    return key.transpose(0, 1), value.transpose(0, 1)


def test_pool_layout_and_byte_accounting(model):
    config = model.config
    block_cache = make_block_cache(model, num_blocks=10)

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


def test_paged_prefill_writes_each_request_to_its_own_blocks_in_place(model):
    prompts = [
        [3, 5, 7, 9, 11, 13],
        [17, 19, 23],
    ]  # 长度 6 与 3：紧凑拼为 [1, 9] 无 Padding
    manager = KVCacheManager(BLOCK_SIZE, num_blocks=16)
    # 先让 request 5 占用一些块，保证请求的块不是从 1 开始的连续段
    manager.allocate_slots(5, 5)
    for request_idx, prompt in enumerate(prompts):
        manager.allocate_slots(request_idx, len(prompt))
    block_cache = make_block_cache(model)
    runner = PagedRunner(model)

    with torch.inference_mode():
        step_inputs = runner.prepare_prefill_inputs(
            prompts,
            [0, 0],
            [manager.block_table(request_idx) for request_idx in range(len(prompts))],
            BLOCK_SIZE,
        )
        assert tuple(step_inputs.input_ids.shape) == (1, 9)
        assert step_inputs.input_ids.is_contiguous()
        assert step_inputs.metadata.slot_mapping.is_contiguous()
        assert step_inputs.logits_indices.tolist() == [5, 8]
        runner.run_step(step_inputs, block_cache)

    for request_idx, prompt in enumerate(prompts):
        reference = prefill_dense_reference(model, [prompt])
        for layer_idx, (ref_key, ref_value) in enumerate(reference):
            key, value = gather_request_kv(
                block_cache,
                layer_idx,
                manager.block_table(request_idx),
                len(prompt),
            )
            torch.testing.assert_close(key, ref_key[0], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(value, ref_value[0], atol=1e-5, rtol=1e-5)
    # 请求 5 的块与其他请求不相交，未被写入
    for block_id in manager.block_table(5):
        assert not block_cache.kv_pools[0][0][block_id].any()


def test_prepare_decode_inputs_builds_contiguous_flat_metadata(model):
    runner = PagedRunner(model)
    # 请求 A 位于位置 5（context 6，块 [9, 4]）；请求 B 位于位置 2（context 3，块 [7]）
    decode_inputs = runner.prepare_decode_inputs(
        block_tables=[[9, 4], [7]],
        last_tokens=[11, 22],
        positions=[5, 2],
        block_size=BLOCK_SIZE,
    )

    assert decode_inputs.input_ids.tolist() == [[11, 22]]
    assert decode_inputs.position_ids.tolist() == [[5, 2]]
    assert decode_inputs.logits_indices.tolist() == [0, 1]
    metadata = decode_inputs.metadata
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
    assert metadata.block_tables.is_contiguous()


@pytest.mark.parametrize("block_size", [1, 3, 4, 16])
def test_paged_decode_logits_match_dense_decode(model, block_size):
    """长短不一的请求混合 Prefill + Decode：逐步 Logits 与各请求独立 Dense 的最大绝对误差 <= 1e-4，K/V 一致。"""
    prompts = [[3, 5, 7, 9, 11, 13, 15], [17, 19, 23], [29]]
    steps = 5
    manager = KVCacheManager(block_size, num_blocks=64)
    block_cache = make_block_cache(model, num_blocks=64, block_size=block_size)
    runner = PagedRunner(model)
    for request_idx, prompt in enumerate(prompts):
        manager.allocate_slots(request_idx, len(prompt))

    with torch.inference_mode():
        prefill_inputs = runner.prepare_prefill_inputs(
            prompts,
            [0] * len(prompts),
            [manager.block_table(request_idx) for request_idx in range(len(prompts))],
            block_size,
        )
        runner.run_step(prefill_inputs, block_cache)

    dense_caches = [prefill_dense_reference(model, [p]) for p in prompts]
    tokens = [[(i * 13 + 2) % 90 + 1] for i in range(len(prompts))]
    lengths = [len(p) for p in prompts]

    with torch.inference_mode():
        for _ in range(steps):
            for request_idx in range(len(prompts)):
                assert manager.allocate_slots(request_idx, 1)
            decode_inputs = runner.prepare_decode_inputs(
                [manager.block_table(request_idx) for request_idx in range(len(prompts))],
                last_tokens=[t[-1] for t in tokens],
                positions=lengths,
                block_size=block_size,
            )
            paged_logits, _ = model(
                decode_inputs.input_ids,
                position_ids=decode_inputs.position_ids,
                attn_metadata=decode_inputs.metadata._replace(
                    kv_pools=tuple(block_cache.kv_pools)
                ),
                logits_indices=decode_inputs.logits_indices,
            )

            for request_idx in range(len(prompts)):
                past_len = lengths[request_idx]
                dense_logits, dense_caches[request_idx] = model(
                    torch.tensor([[tokens[request_idx][-1]]]),
                    position_ids=torch.tensor([[past_len]]),
                    attn_metadata=DenseAttentionMetadata(
                        attention_mask=torch.ones((1, past_len + 1), dtype=torch.bool),
                        past_key_values=tuple(dense_caches[request_idx]),
                    ),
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
                block_cache,
                layer_idx,
                manager.block_table(request_idx),
                lengths[request_idx],
            )
            torch.testing.assert_close(key, dense_key[0], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(value, dense_value[0], atol=1e-5, rtol=1e-5)


def test_paged_decode_ignores_stale_data_in_recycled_blocks(model):
    """释放不清零的块被新请求复用后，块内尾部残留的旧数据必须被 context_lens 屏蔽，不得污染新请求。"""
    block_size = 4
    manager = KVCacheManager(block_size, num_blocks=8)
    block_cache = make_block_cache(model, num_blocks=8, block_size=block_size)
    runner = PagedRunner(model)

    def prefill_and_decode_once(
        target_manager: KVCacheManager,
        target_cache: PagedBlockCache,
        request_idx: int,
        prompt: list[int],
    ) -> torch.Tensor:
        target_manager.allocate_slots(request_idx, len(prompt))
        with torch.inference_mode():
            prefill_in = runner.prepare_prefill_inputs(
                [prompt], [0], [target_manager.block_table(request_idx)], block_size
            )
            runner.run_step(prefill_in, target_cache)
            target_manager.allocate_slots(request_idx, 1)
            decode_in = runner.prepare_decode_inputs(
                [target_manager.block_table(request_idx)],
                [7],
                [len(prompt)],
                block_size,
            )
            logits, _ = model(
                decode_in.input_ids,
                position_ids=decode_in.position_ids,
                attn_metadata=decode_in.metadata._replace(
                    kv_pools=tuple(target_cache.kv_pools)
                ),
                logits_indices=decode_in.logits_indices,
            )
            return logits

    prefill_and_decode_once(manager, block_cache, 0, [3, 5, 7, 9, 11, 13, 15])
    manager.free(0)
    recycled = prefill_and_decode_once(manager, block_cache, 1, [17, 19])

    fresh_block_cache = make_block_cache(model, num_blocks=8, block_size=block_size)
    fresh = KVCacheManager(block_size, num_blocks=8)
    expected = prefill_and_decode_once(fresh, fresh_block_cache, 1, [17, 19])

    torch.testing.assert_close(recycled, expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("block_size", [1, 3, 4, 16])
def test_chunked_prefill_matches_one_shot_prefill_kv_and_skips_intermediate_lm_head(
    model, block_size
):
    """分轮 chunk Prefill（同批各行 start 不同）后，K/V 与整段 Prefill 一致，中间 chunk 跳过 lm_head。"""
    prompts = [
        [(j * 5 + 3) % 80 + 1 for j in range(11)],
        [(j * 7 + 2) % 80 + 1 for j in range(6)],
    ]
    # 第 1 轮全是中间 chunk（should_sample 全 False -> next_tokens 为空，完全跳过 lm_head）
    rounds = [[(0, 0, 5), (1, 0, 2)], [(0, 5, 8), (1, 2, 6)], [(0, 8, 11)]]
    manager = KVCacheManager(block_size, num_blocks=64)
    block_cache = make_block_cache(model, num_blocks=64, block_size=block_size)
    runner = PagedRunner(model)
    first_tokens: dict[int, int] = {}

    with torch.inference_mode():
        for round_idx, chunks in enumerate(rounds):
            for request_idx, start, end in chunks:
                assert manager.allocate_slots(request_idx, end - start)
            block_tables = [
                manager.block_table(request_idx) for request_idx, _, _ in chunks
            ]
            starts = [start for _, start, _ in chunks]
            is_last_flags = [
                end == len(prompts[request_idx]) for request_idx, _, end in chunks
            ]
            step_inputs = runner.prepare_prefill_inputs(
                [prompts[request_idx][start:end] for request_idx, start, end in chunks],
                starts,
                block_tables,
                block_size,
                should_sample=is_last_flags,
            )
            if round_idx == 0:
                assert step_inputs.logits_indices.numel() == 0
            step_out = runner.run_step(
                step_inputs, block_cache, should_capture_logits=True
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
        input_ids, attention_mask, position_ids, _ = _left_pad_sequences([prompt], 0, CPU)
        with torch.inference_mode():
            logits, _ = model(
                input_ids,
                position_ids=position_ids,
                attn_metadata=DenseAttentionMetadata(attention_mask=attention_mask),
            )
        assert first_tokens[request_idx] == int(logits[0, -1].argmax())
        for layer_idx, (ref_key, ref_value) in enumerate(reference):
            key, value = gather_request_kv(
                block_cache,
                layer_idx,
                manager.block_table(request_idx),
                len(prompt),
            )
            torch.testing.assert_close(key, ref_key[0], atol=1e-5, rtol=0)
            torch.testing.assert_close(value, ref_value[0], atol=1e-5, rtol=0)


def test_paged_prefill_matches_slot_runner_prefill_tokens_and_logits(model):
    """全部行 start 为 0：PagedRunner 与 SlotRunner 的首 Token 及末位 Logits 误差 <= 1e-5。"""
    prompts = [[3, 5, 7, 9, 11, 13], [17, 19, 23]]
    paged_runner = PagedRunner(model)
    slot_runner = SlotRunner(model)
    block_cache = make_block_cache(model)
    block_tables = [[1, 2], [3]]

    with torch.inference_mode():
        step_inputs = paged_runner.prepare_prefill_inputs(
            prompts, [0, 0], block_tables, BLOCK_SIZE
        )
        paged_out = paged_runner.run_step(
            step_inputs, block_cache, should_capture_logits=True
        )
        whole_out = slot_runner.run_prefill_step(prompts, should_capture_logits=True)

    assert paged_out.next_tokens == whole_out.next_tokens
    assert paged_out.captured_logits is not None and whole_out.last_logits is not None
    torch.testing.assert_close(
        paged_out.captured_logits, whole_out.last_logits, atol=1e-5, rtol=1e-5
    )
