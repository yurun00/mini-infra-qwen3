"""PagedBlockCache 与统一 PagedRunner 单元测试（CPU，tiny 模型，float32）：
验证 physical block pool 布局、统一 Paged Prefill / Chunked Prefill / Decode 层内就地写池、
按需 lm_head 切片（logits_indices）与 Dense 参考的数值等价。
"""

import pytest
import torch

from mini_infra.core import KVCacheManager
from mini_infra.model import PastKeyValue
from mini_infra.verification.smoke import dense_eager_forward
from mini_infra.worker import PagedBlockCache, PagedBlockPoolSpec, PagedRunner
from mini_infra.worker.base_runner import _left_pad_sequences
from mini_infra.worker.legacy import SlotRunner

CPU = torch.device("cpu")
BLOCK_SIZE = 4


@pytest.fixture
def model(diverse_model):
    return diverse_model


def make_paged_runner(model, num_blocks=16, block_size=BLOCK_SIZE) -> PagedRunner:
    runner = PagedRunner(model, block_size)
    runner.initialize_kv_cache(num_blocks)
    return runner


def prefill_dense_reference(model, prompts: list[list[int]]) -> list[PastKeyValue]:
    input_ids, attention_mask, position_ids, _ = _left_pad_sequences(prompts, 0, CPU)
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


def test_runner_owns_kv_cache_lifecycle_and_guards_uninitialized_access(model):
    """PagedRunner 私有持有物理池（不暴露公开访问入口），初始化前拒绝前向，初始化返回纯元数据 PagedBlockPoolSpec。"""
    config = model.config
    runner = PagedRunner(model, BLOCK_SIZE)
    assert not hasattr(runner, "block_cache")
    assert not hasattr(runner, "kv_pools")
    step_inputs = runner.prepare_prefill_inputs([[3, 5, 7]], [0], [[1]])

    for accessor in (
        lambda: runner.run_forward(step_inputs),
        lambda: runner.run_step(step_inputs),
    ):
        with pytest.raises(RuntimeError, match="initialize_kv_cache"):
            accessor()

    pool_spec = runner.initialize_kv_cache(num_blocks=10)
    expected_block_bytes = (
        2
        * config.num_hidden_layers
        * BLOCK_SIZE
        * config.num_key_value_heads
        * config.head_dim
        * 4
    )
    assert isinstance(pool_spec, PagedBlockPoolSpec)
    block_cache = runner._require_block_cache()
    assert pool_spec == block_cache.spec
    assert pool_spec.num_blocks == 10
    assert pool_spec.block_size == BLOCK_SIZE
    assert pool_spec.bytes_per_block == expected_block_bytes
    assert pool_spec.total_bytes == 10 * expected_block_bytes
    assert isinstance(block_cache.kv_pools, tuple)
    assert len(block_cache.kv_pools) == config.num_hidden_layers
    assert tuple(block_cache.kv_pools[0][0].shape) == (
        10,
        BLOCK_SIZE,
        config.num_key_value_heads,
        config.head_dim,
    )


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
    runner = make_paged_runner(model)

    with torch.inference_mode():
        step_inputs = runner.prepare_prefill_inputs(
            prompts,
            [0, 0],
            [manager.block_table(request_idx) for request_idx in range(len(prompts))],
        )
        assert tuple(step_inputs.input_ids.shape) == (1, 9)
        assert step_inputs.input_ids.is_contiguous()
        assert step_inputs.raw_attn_metadata.slot_mapping.is_contiguous()
        assert step_inputs.logits_indices.tolist() == [5, 8]
        runner.run_step(step_inputs)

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


def test_prepare_decode_inputs_builds_contiguous_flat_metadata(model):
    runner = PagedRunner(model, BLOCK_SIZE)
    # 请求 A 位于位置 5（context 6，块 [9, 4]）；请求 B 位于位置 2（context 3，块 [7]）
    decode_inputs = runner.prepare_decode_inputs(
        block_tables=[[9, 4], [7]],
        last_tokens=[11, 22],
        positions=[5, 2],
    )

    assert decode_inputs.input_ids.tolist() == [[11, 22]]
    assert decode_inputs.position_ids.tolist() == [[5, 2]]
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
    assert metadata.block_tables.is_contiguous()


@pytest.mark.parametrize("block_size", [1, 3, 4, 16])
def test_paged_decode_logits_match_dense_decode(model, block_size):
    """长短不一的请求混合 Prefill + Decode：逐步 Logits 与各请求独立 Dense 的最大绝对误差 <= 1e-4，K/V 一致。"""
    prompts = [[3, 5, 7, 9, 11, 13, 15], [17, 19, 23], [29]]
    steps = 5
    manager = KVCacheManager(block_size, num_blocks=64)
    runner = make_paged_runner(model, num_blocks=64, block_size=block_size)
    for request_idx, prompt in enumerate(prompts):
        manager.allocate_slots(request_idx, len(prompt))

    with torch.inference_mode():
        prefill_inputs = runner.prepare_prefill_inputs(
            prompts,
            [0] * len(prompts),
            [manager.block_table(request_idx) for request_idx in range(len(prompts))],
        )
        runner.run_step(prefill_inputs)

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
            )
            paged_logits = runner.run_forward(decode_inputs)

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


def test_paged_decode_ignores_stale_data_in_recycled_blocks(model):
    """释放不清零的块被新请求复用后，块内尾部残留的旧数据必须被 context_lens 屏蔽，不得污染新请求。"""
    block_size = 4
    manager = KVCacheManager(block_size, num_blocks=8)
    runner = make_paged_runner(model, num_blocks=8, block_size=block_size)

    def prefill_and_decode_once(
        target_manager: KVCacheManager,
        target_runner: PagedRunner,
        request_idx: int,
        prompt: list[int],
    ) -> torch.Tensor:
        target_manager.allocate_slots(request_idx, len(prompt))
        with torch.inference_mode():
            prefill_in = target_runner.prepare_prefill_inputs(
                [prompt], [0], [target_manager.block_table(request_idx)]
            )
            target_runner.run_step(prefill_in)
            target_manager.allocate_slots(request_idx, 1)
            decode_in = target_runner.prepare_decode_inputs(
                [target_manager.block_table(request_idx)],
                [7],
                [len(prompt)],
            )
            return target_runner.run_forward(decode_in)

    prefill_and_decode_once(manager, runner, 0, [3, 5, 7, 9, 11, 13, 15])
    manager.free(0)
    recycled = prefill_and_decode_once(manager, runner, 1, [17, 19])

    fresh_runner = make_paged_runner(model, num_blocks=8, block_size=block_size)
    fresh = KVCacheManager(block_size, num_blocks=8)
    expected = prefill_and_decode_once(fresh, fresh_runner, 1, [17, 19])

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
    runner = make_paged_runner(model, num_blocks=64, block_size=block_size)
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
                should_sample=is_last_flags,
            )
            if round_idx == 0:
                assert step_inputs.logits_indices.numel() == 0
            step_out = runner.run_step(step_inputs, should_capture_logits=True)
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


def test_paged_prefill_matches_slot_runner_prefill_tokens_and_logits(model):
    """全部行 start 为 0：PagedRunner 与 SlotRunner 的首 Token 及末位 Logits 误差 <= 1e-5。"""
    prompts = [[3, 5, 7, 9, 11, 13], [17, 19, 23]]
    paged_runner = make_paged_runner(model)
    slot_runner = SlotRunner(model)
    block_tables = [[1, 2], [3]]

    with torch.inference_mode():
        step_inputs = paged_runner.prepare_prefill_inputs(prompts, [0, 0], block_tables)
        paged_out = paged_runner.run_step(step_inputs, should_capture_logits=True)
        whole_out = slot_runner.run_prefill_step(prompts, should_capture_logits=True)

    assert paged_out.next_tokens == whole_out.next_tokens
    assert paged_out.captured_logits is not None and whole_out.last_logits is not None
    torch.testing.assert_close(
        paged_out.captured_logits, whole_out.last_logits, atol=1e-5, rtol=1e-5
    )


def test_runtime_outside_worker_never_touches_paged_block_cache():
    """除 ④ Worker 层外，五层运行时栈内严禁导入 PagedBlockCache 或穿透访问 Runner 私有物理池。"""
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
