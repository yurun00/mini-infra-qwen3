"""attention backend 抽象（Dense / Paged 对称协议、eager / flash 选择、EngineConfig 与 CLI
联动）的 CPU 单元测试。

flash backend 的 Triton Kernel 数值正确性需要 CUDA，见
tests/gpu/parity/test_flash_attention_parity.py。
"""

import argparse
from dataclasses import replace

import pytest
import torch

from mini_infra.cli.commands.run import (
    add_run_args,
    build_engine_config,
    resolve_compare_feature,
)
from mini_infra.config import (
    ATTENTION_BACKEND_KINDS,
    BatchingMethod,
    DenseCacheConfig,
    EngineConfig,
    parse_attention_backend_kind,
)
from mini_infra.model import (
    EAGER_ATTENTION_BACKEND,
    get_attn_backend,
)
from mini_infra.model.attention import (
    EagerAttentionMetadata,
    EagerAttentionMetadataBuilder,
    RawAttentionMetadata,
)
from mini_infra.model.attention.backend import write_kv_to_paged_pool
from mini_infra.model.legacy import (
    DENSE_EAGER_ATTENTION_BACKEND,
    DenseEagerAttentionMetadata,
    DenseEagerAttentionMetadataBuilder,
    RawDenseAttentionMetadata,
    ensure_dense_model,
    get_dense_attn_backend,
)
from mini_infra.verification.smoke import build_tiny_model
from mini_infra.worker import BlockTableUpdate, ModelRunner, PagedBlockCache, SeqInput
from mini_infra.worker.legacy import LockstepRunner, SlotRunner


def test_parse_attention_backend_kind():
    assert ATTENTION_BACKEND_KINDS == ("eager", "flash")
    for kind in ATTENTION_BACKEND_KINDS:
        assert parse_attention_backend_kind(kind) == kind
    with pytest.raises(ValueError, match="未知 attention backend"):
        parse_attention_backend_kind("sdpa")


def test_get_dense_and_spine_eager_backends_are_distinct_singletons():
    dense_backend = get_dense_attn_backend("eager")
    spine_backend = get_attn_backend("eager")
    assert dense_backend is DENSE_EAGER_ATTENTION_BACKEND
    assert spine_backend is EAGER_ATTENTION_BACKEND
    assert dense_backend is not spine_backend
    assert dense_backend.kind == "eager"
    assert spine_backend.kind == "eager"


def test_dense_eager_metadata_builder_causal_with_left_padding_and_past_len():
    """Chunked Prefill 形态：历史 past_len=3、本步 query_len=2，第 1 行左 padding 2 个位
    置。"""
    assert (
        DENSE_EAGER_ATTENTION_BACKEND.get_builder_cls()
        is DenseEagerAttentionMetadataBuilder
    )
    attention_mask = torch.tensor(
        [[True, True, True, True, True], [False, False, True, True, True]]
    )
    builder = DenseEagerAttentionMetadataBuilder(dtype=torch.float32)
    attn_metadata = builder.build(
        RawDenseAttentionMetadata(attention_mask=attention_mask, past_len=3)
    )
    assert isinstance(attn_metadata, DenseEagerAttentionMetadata)
    assert (attn_metadata.batch_size, attn_metadata.kv_len) == (2, 5)
    attn_bias = attn_metadata.attn_bias
    assert attn_bias.dtype == torch.float32

    assert attn_bias.shape == (2, 1, 2, 5)
    is_allowed = attn_bias == 0.0
    # Query 行 q 可见 k <= 3 + q 且 attention_mask[b, k]
    expected = torch.tensor(
        [
            [[True, True, True, True, False], [True, True, True, True, True]],
            [[False, False, True, True, False], [False, False, True, True, True]],
        ]
    )
    assert torch.equal(is_allowed[:, 0], expected)
    assert torch.all(attn_bias[~is_allowed] == torch.finfo(torch.float32).min)


def test_eager_metadata_builder_decode_varlen_and_mixed_split():
    """EagerAttentionMetadataBuilder 按 num_decode_seqs 预计算纯 Decode、纯 Varlen 与 P+D
    混批分流偏置。"""
    assert EAGER_ATTENTION_BACKEND.get_builder_cls() is EagerAttentionMetadataBuilder
    builder = EagerAttentionMetadataBuilder(
        block_size=4, dtype=torch.float32, num_kv_heads=2
    )
    decode_metadata = builder.build(
        RawAttentionMetadata(
            slot_mapping=torch.tensor([5, 6]),
            query_start_loc=torch.tensor([0, 1, 2]),
            block_tables=torch.tensor([[1, 2], [1, 0]]),
            context_lens=torch.tensor([5, 3]),
            max_query_len=1,
            num_decode_seqs=2,
        )
    )
    assert isinstance(decode_metadata, EagerAttentionMetadata)
    assert decode_metadata.num_decode_seqs == 2
    assert decode_metadata.max_prefill_query_len == 0
    assert decode_metadata.slot_mapping.tolist() == [5, 6]
    decode_bias = decode_metadata.decode_attn_bias
    assert decode_bias is not None and decode_bias.dtype == torch.float32
    assert decode_metadata.prefill_attn_bias is None
    assert decode_metadata.prefill_padded_row_indices is None
    assert decode_bias.shape == (2, 1, 1, 8)
    assert torch.equal(
        decode_bias[:, 0, 0] == 0.0,
        torch.tensor(
            [
                [True, True, True, True, True, False, False, False],
                [True, True, True, False, False, False, False, False],
            ]
        ),
    )

    varlen_metadata = builder.build(
        RawAttentionMetadata(
            slot_mapping=torch.tensor([4, 5, 8]),
            query_start_loc=torch.tensor([0, 2, 3]),
            block_tables=torch.tensor([[1, 0], [2, 0]]),
            context_lens=torch.tensor([2, 1]),
            max_query_len=2,
            num_decode_seqs=0,
        )
    )
    assert varlen_metadata.num_decode_seqs == 0
    assert varlen_metadata.max_prefill_query_len == 2
    assert varlen_metadata.decode_attn_bias is None
    assert (
        varlen_metadata.prefill_attn_bias is not None
        and varlen_metadata.prefill_attn_bias.shape == (2, 1, 2, 8)
    )
    varlen_rows = varlen_metadata.prefill_padded_row_indices
    assert varlen_rows is not None
    assert varlen_rows.tolist() == [0, 1, 2]

    # P+D 混批：前 2 条为 Decode（q_len=1），后 2 条为 Varlen（q_len=3, 1）；Decode 偏置保
    # 持 1 行，不膨胀为 3 行
    mixed_metadata = builder.build(
        RawAttentionMetadata(
            slot_mapping=torch.tensor([5, 6, 8, 9, 10, 12]),
            query_start_loc=torch.tensor([0, 1, 2, 5, 6]),
            block_tables=torch.tensor([[1, 2], [1, 0], [2, 3], [3, 0]]),
            context_lens=torch.tensor([6, 3, 5, 2]),
            max_query_len=3,
            num_decode_seqs=2,
        )
    )
    assert mixed_metadata.num_decode_seqs == 2
    assert mixed_metadata.max_prefill_query_len == 3
    assert (
        mixed_metadata.decode_attn_bias is not None
        and mixed_metadata.decode_attn_bias.shape == (2, 1, 1, 8)
    )
    assert (
        mixed_metadata.prefill_attn_bias is not None
        and mixed_metadata.prefill_attn_bias.shape == (2, 1, 3, 8)
    )
    assert (
        mixed_metadata.prefill_padded_row_indices is not None
        and mixed_metadata.prefill_padded_row_indices.tolist() == [0, 1, 2, 3]
    )


def test_flash_metadata_builder_split_kv_plan_on_cpu(monkeypatch):
    """纯 CPU 验证 FlashAttentionMetadataBuilder 的 Split-KV 分片方案与层间透传（零
    Triton 依赖）。"""
    import mini_infra.model.attention.flash as flash_mod
    from mini_infra.model.attention.flash import (
        FlashAttentionBackend,
        FlashAttentionMetadata,
        FlashAttentionMetadataBuilder,
    )

    def _build_meta(
        *,
        num_decode_seqs: int,
        num_kv_heads: int,
        max_blocks: int,
        block_size: int = 16,
        dtype: torch.dtype = torch.float16,
    ) -> FlashAttentionMetadata:
        num_seqs = max(1, num_decode_seqs)
        q_len = 1 if num_decode_seqs > 0 else 3
        builder = FlashAttentionMetadataBuilder(
            block_size=block_size, dtype=dtype, num_kv_heads=num_kv_heads
        )
        return builder.build(
            RawAttentionMetadata(
                slot_mapping=torch.arange(16, 16 + num_seqs * q_len),
                query_start_loc=torch.arange(0, num_seqs * q_len + 1, q_len),
                block_tables=torch.zeros((num_seqs, max_blocks), dtype=torch.long),
                context_lens=torch.full((num_seqs,), q_len, dtype=torch.long),
                max_query_len=q_len,
                num_decode_seqs=num_decode_seqs,
            )
        )

    # 无 Decode 序列（纯 Prefill / Speculative Verify）返回 (0, 0)
    prefill_meta = _build_meta(num_decode_seqs=0, num_kv_heads=8, max_blocks=64)
    assert prefill_meta.decode_num_splits == 0
    assert prefill_meta.decode_split_kv_len == 0

    # 短上下文容量 (< 256) 或大并发 (base_ctas >= 64) 保持单 pass (= 1)
    short_meta = _build_meta(num_decode_seqs=1, num_kv_heads=8, max_blocks=15)
    assert short_meta.decode_num_splits == 1
    assert short_meta.decode_split_kv_len == 15 * 16

    wide_meta = _build_meta(num_decode_seqs=8, num_kv_heads=8, max_blocks=64)
    assert wide_meta.decode_num_splits == 1
    assert wide_meta.decode_split_kv_len == 64 * 16

    # float32 使用 block_n=32，同样可触发 Split-KV 且上限不超过 8
    fp32_meta = _build_meta(
        num_decode_seqs=1, num_kv_heads=4, max_blocks=256, dtype=torch.float32
    )
    assert fp32_meta.decode_num_splits == 8
    assert fp32_meta.decode_split_kv_len == 512

    # 小并发长上下文触发 Split-KV（max_context_capacity=1024 -> 4 splits × 256）
    split_meta = _build_meta(num_decode_seqs=2, num_kv_heads=8, max_blocks=64)
    assert isinstance(split_meta, FlashAttentionMetadata)
    assert split_meta.decode_num_splits == 4
    assert split_meta.decode_split_kv_len == 256

    # 验证 FlashAttentionBackend.forward 直接透传 metadata 算好的 split plan，不在层内重算
    captured_plans: list[tuple[int, int] | None] = []

    def _fake_paged_forward(*args, decode_split_kv_plan=None, **_kwargs):
        captured_plans.append(decode_split_kv_plan)
        return torch.zeros_like(args[0])

    monkeypatch.setattr(flash_mod, "write_kv_to_paged_pool", lambda *_a, **_kw: None)
    monkeypatch.setattr(flash_mod, "paged_flash_attention_forward", _fake_paged_forward)
    backend = object.__new__(FlashAttentionBackend)
    q = torch.zeros((2, 32, 16), dtype=torch.float16)
    k = torch.zeros((2, 8, 16), dtype=torch.float16)
    v = torch.zeros((2, 8, 16), dtype=torch.float16)
    pool = (
        torch.zeros((4, 16, 8, 16), dtype=torch.float16),
        torch.zeros((4, 16, 8, 16), dtype=torch.float16),
    )
    backend.forward(q, k, v, pool, split_meta, scaling=0.25)
    assert captured_plans == [(4, 256)]


def test_paged_runner_and_eager_backend_mixed_split_matches_serial(tiny_model_config):
    """ModelRunner 统计前导单 Token 数，且 EagerAttentionBackend 混批分流输出与逐序列独立
    计算严格一致。"""
    runner = ModelRunner(tiny_model_config, "cpu", block_size=4)
    model = runner.model
    runner.initialize_input_batch(max_blocks_per_req=7, max_num_tokens=28)
    batch = runner.input_batch
    assert (
        batch.prepare_step(
            [SeqInput(0, [1], 3), SeqInput(1, [2], 1)],
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=[(0, [1]), (1, [2])]
            ),
        ).raw_attn_metadata.num_decode_seqs
        == 2
    )
    assert (
        batch.prepare_step(
            [SeqInput(0, [1, 2], 0), SeqInput(1, [3], 2)],
        ).raw_attn_metadata.num_decode_seqs
        == 0
    )
    assert (
        batch.prepare_step(
            [
                SeqInput(0, [1], 3),
                SeqInput(1, [2, 3, 4], 0),
                SeqInput(2, [5], 1),
            ],
            block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(2, [3])]),
        ).raw_attn_metadata.num_decode_seqs
        == 1
    )
    runner.clear_batch()

    generator = torch.Generator().manual_seed(42)
    num_heads = model.config.num_attention_heads
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.head_dim
    scaling = head_dim**-0.5
    key_pool = torch.randn((9, 4, num_kv_heads, head_dim), generator=generator)
    value_pool = torch.randn((9, 4, num_kv_heads, head_dim), generator=generator)
    key_pool[0].zero_()
    value_pool[0].zero_()

    seq_inputs = [
        SeqInput(0, [1], start_pos=5),
        SeqInput(1, [2], start_pos=2),
        SeqInput(2, [3, 4, 5, 6], start_pos=3),
        SeqInput(3, [7], start_pos=4),
        SeqInput(4, [8, 9, 10], start_pos=0),
    ]
    mixed_inputs = batch.prepare_step(
        seq_inputs,
        block_table_update=BlockTableUpdate(
            new_blocks_by_batch_slot=[
                (0, [2, 5]),
                (1, [1]),
                (2, [3, 6]),
                (3, [4, 7]),
                (4, [8]),
            ]
        ),
    )
    assert mixed_inputs.raw_attn_metadata.num_decode_seqs == 2
    total_tokens = mixed_inputs.input_ids.shape[0]
    query = torch.randn((total_tokens, num_heads, head_dim), generator=generator)
    key = torch.randn((total_tokens, num_kv_heads, head_dim), generator=generator)
    value = torch.randn((total_tokens, num_kv_heads, head_dim), generator=generator)

    mixed_key_pool = key_pool.clone()
    mixed_value_pool = value_pool.clone()
    mixed_out = EAGER_ATTENTION_BACKEND.forward(
        query,
        key,
        value,
        (mixed_key_pool, mixed_value_pool),
        runner.attn_metadata_builder.build(mixed_inputs.raw_attn_metadata),
        scaling,
    )

    serial_key_pool = key_pool.clone()
    serial_value_pool = value_pool.clone()
    offset = 0
    serial_slices = []
    for seq in seq_inputs:
        q_len = len(seq.token_ids)
        single_inputs = batch.prepare_step([seq])
        single_out = EAGER_ATTENTION_BACKEND.forward(
            query[offset : offset + q_len],
            key[offset : offset + q_len],
            value[offset : offset + q_len],
            (serial_key_pool, serial_value_pool),
            runner.attn_metadata_builder.build(single_inputs.raw_attn_metadata),
            scaling,
        )
        serial_slices.append(single_out)
        offset += q_len

    expected = torch.cat(serial_slices, dim=0)
    assert mixed_out.shape == expected.shape and mixed_out.is_contiguous()
    assert torch.allclose(mixed_out, expected, atol=1e-6)
    assert torch.equal(mixed_key_pool, serial_key_pool)
    assert torch.equal(mixed_value_pool, serial_value_pool)


def test_decoder_layer_pre_and_post_attention_match_forward(tiny_model_config):
    """Qwen3DecoderLayer.pre_attention + AttentionBackend(out=) + post_attention 与
    forward 严格等价。"""
    runner = ModelRunner(tiny_model_config, "cpu", block_size=4)
    model = runner.model
    layer = model.model.layers[0]
    runner.initialize_input_batch(max_blocks_per_req=4, max_num_tokens=16)
    step_inputs = runner.input_batch.prepare_step(
        [SeqInput(0, [1], start_pos=2), SeqInput(1, [2, 3, 4], start_pos=0)],
        block_table_update=BlockTableUpdate(
            new_blocks_by_batch_slot=[(0, [1]), (1, [2])]
        ),
    )
    attn_metadata = runner.attn_metadata_builder.build(step_inputs.raw_attn_metadata)

    generator = torch.Generator().manual_seed(7)
    num_tokens = step_inputs.input_ids.shape[0]
    hidden_states = torch.randn(
        (num_tokens, model.config.hidden_size), generator=generator
    )
    cosine, sine = model.model.rotary_emb(step_inputs.position_ids, hidden_states.dtype)

    pool_shape = (
        4,
        4,
        model.config.num_key_value_heads,
        model.config.head_dim,
    )
    base_key_pool = torch.randn(pool_shape, generator=generator)
    base_value_pool = torch.randn(pool_shape, generator=generator)

    fwd_pool = (base_key_pool.clone(), base_value_pool.clone())
    split_pool = (base_key_pool.clone(), base_value_pool.clone())
    out_dim = model.config.num_attention_heads * model.config.head_dim
    out_buf = torch.full((num_tokens + 2, out_dim), -77.0)

    with torch.inference_mode():
        expected = layer(
            hidden_states,
            cosine,
            sine,
            fwd_pool,
            attn_metadata,
            EAGER_ATTENTION_BACKEND,
        )
        query, key, value = layer.pre_attention(hidden_states, cosine, sine)
        attn_out = EAGER_ATTENTION_BACKEND.forward(
            query,
            key,
            value,
            split_pool,
            attn_metadata,
            layer.self_attn.scaling,
            out=out_buf[:num_tokens],
        )
        actual = layer.post_attention(hidden_states, attn_out)

    assert attn_out is not out_buf
    assert attn_out.data_ptr() == out_buf.data_ptr()
    assert torch.all(out_buf[num_tokens:] == -77.0)
    assert torch.allclose(actual, expected, atol=1e-6)
    assert torch.equal(split_pool[0], fwd_pool[0])
    assert torch.equal(split_pool[1], fwd_pool[1])


@pytest.mark.parametrize(
    ("seq_inputs", "new_blocks"),
    [
        # Decode-only
        (
            [SeqInput(0, [1], start_pos=2), SeqInput(1, [2], start_pos=1)],
            [(0, [1]), (1, [2])],
        ),
        # Prefill-only
        (
            [SeqInput(0, [1, 2, 3], start_pos=0), SeqInput(1, [4, 5], start_pos=0)],
            [(0, [1]), (1, [2])],
        ),
        # Mixed (leading decode + trailing prefill)
        (
            [SeqInput(0, [1], start_pos=2), SeqInput(1, [2, 3, 4], start_pos=0)],
            [(0, [1]), (1, [2])],
        ),
    ],
)
def test_eager_attention_backend_out_buffer_in_place_and_sentinel_isolation(
    tiny_model_config, seq_inputs, new_blocks
):
    """EagerAttentionBackend.forward(..., out=) 在 Decode/Prefill/MIXED 原地写回并隔离
    哨兵。"""
    runner = ModelRunner(tiny_model_config, "cpu", block_size=4)
    model = runner.model
    runner.initialize_input_batch(max_blocks_per_req=4, max_num_tokens=16)
    step_inputs = runner.input_batch.prepare_step(
        seq_inputs,
        block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=new_blocks),
    )
    attn_metadata = runner.attn_metadata_builder.build(step_inputs.raw_attn_metadata)

    generator = torch.Generator().manual_seed(11)
    num_tokens = step_inputs.input_ids.shape[0]
    num_heads = model.config.num_attention_heads
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.head_dim
    out_dim = num_heads * head_dim
    scaling = head_dim**-0.5

    query = torch.randn((num_tokens, num_heads, head_dim), generator=generator)
    key = torch.randn((num_tokens, num_kv_heads, head_dim), generator=generator)
    value = torch.randn((num_tokens, num_kv_heads, head_dim), generator=generator)
    base_k = torch.randn((4, 4, num_kv_heads, head_dim), generator=generator)
    base_v = torch.randn((4, 4, num_kv_heads, head_dim), generator=generator)

    ref_pool = (base_k.clone(), base_v.clone())
    out_pool = (base_k.clone(), base_v.clone())
    expected = EAGER_ATTENTION_BACKEND.forward(
        query, key, value, ref_pool, attn_metadata, scaling
    )

    sentinel = -999.0
    backing = torch.full((num_tokens + 3, out_dim), sentinel)
    out_slice = backing[:num_tokens]
    actual = EAGER_ATTENTION_BACKEND.forward(
        query, key, value, out_pool, attn_metadata, scaling, out=out_slice
    )
    assert actual is out_slice
    assert actual.data_ptr() == backing.data_ptr()
    assert torch.allclose(actual, expected, atol=1e-6)
    assert torch.all(backing[num_tokens:] == sentinel)
    assert torch.equal(out_pool[0], ref_pool[0])
    assert torch.equal(out_pool[1], ref_pool[1])


def test_eager_attention_backend_rejects_invalid_out_without_polluting_kv_pool(
    tiny_model_config,
):
    """非法 out 在写池前即拒绝，physical block pool 保持全零不变。"""
    runner = ModelRunner(tiny_model_config, "cpu", block_size=4)
    model = runner.model
    runner.initialize_input_batch(max_blocks_per_req=2, max_num_tokens=8)
    step_inputs = runner.input_batch.prepare_step(
        [SeqInput(0, [1, 2], start_pos=0)],
        block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(0, [1])]),
    )
    attn_metadata = runner.attn_metadata_builder.build(step_inputs.raw_attn_metadata)
    num_tokens = step_inputs.input_ids.shape[0]
    num_heads = model.config.num_attention_heads
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.head_dim
    out_dim = num_heads * head_dim
    query = torch.randn((num_tokens, num_heads, head_dim))
    key = torch.randn((num_tokens, num_kv_heads, head_dim))
    value = torch.randn((num_tokens, num_kv_heads, head_dim))
    kv_pool = (
        torch.zeros((3, 4, num_kv_heads, head_dim)),
        torch.zeros((3, 4, num_kv_heads, head_dim)),
    )

    with pytest.raises(ValueError, match="out 应为"):
        EAGER_ATTENTION_BACKEND.forward(
            query, key, value, kv_pool, attn_metadata, 1.0, out=torch.empty((1, out_dim))
        )
    with pytest.raises(ValueError, match="out dtype"):
        EAGER_ATTENTION_BACKEND.forward(
            query,
            key,
            value,
            kv_pool,
            attn_metadata,
            1.0,
            out=torch.empty((num_tokens, out_dim), dtype=torch.float16),
        )
    non_contig = torch.empty((out_dim, num_tokens)).transpose(0, 1)
    with pytest.raises(ValueError, match="contiguous"):
        EAGER_ATTENTION_BACKEND.forward(
            query, key, value, kv_pool, attn_metadata, 1.0, out=non_contig
        )
    assert torch.count_nonzero(kv_pool[0]) == 0
    assert torch.count_nonzero(kv_pool[1]) == 0


def test_write_kv_to_paged_pool_validates_slot_mapping_shape():
    key = torch.randn((3, 2, 4))
    value = torch.randn((3, 2, 4))
    kv_pool = (torch.zeros((4, 4, 2, 4)), torch.zeros((4, 4, 2, 4)))
    with pytest.raises(ValueError, match="slot_mapping"):
        write_kv_to_paged_pool(key, value, kv_pool, torch.tensor([4, 5]))
    write_kv_to_paged_pool(key, value, kv_pool, torch.tensor([4, 9, 14]))
    assert torch.equal(kv_pool[0][1, 0], key[0])
    assert torch.equal(kv_pool[0][2, 1], key[1])
    assert torch.equal(kv_pool[1][3, 2], value[2])


def test_model_and_dense_wrapper_reject_mismatched_backend(tiny_model_config):
    runner = ModelRunner(tiny_model_config, "cpu", 4)
    model = runner.model
    dense_model = ensure_dense_model(model)
    input_ids = torch.tensor([[1, 2, 3, 4]])
    dense_meta = DenseEagerAttentionMetadataBuilder(dtype=torch.float32).build(
        RawDenseAttentionMetadata(
            attention_mask=torch.ones((1, 4), dtype=torch.bool), past_len=0
        )
    )
    with pytest.raises(TypeError, match="DenseAttentionBackend"):
        dense_model(
            input_ids,
            attn_metadata=dense_meta,
            attn_backend=EAGER_ATTENTION_BACKEND,  # type: ignore[arg-type]
        )

    block_cache = PagedBlockCache(
        num_layers=model.config.num_hidden_layers,
        num_blocks=3,
        block_size=4,
        num_kv_heads=model.config.num_key_value_heads,
        head_dim=model.config.head_dim,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    runner.initialize_input_batch(max_blocks_per_req=2, max_num_tokens=8)
    step_inputs = runner.input_batch.prepare_step(
        [SeqInput(0, [1, 2, 3], 0)],
        block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(0, [1])]),
    )
    paged_meta = runner.attn_metadata_builder.build(step_inputs.raw_attn_metadata)
    # 主干 forward 拒绝非 AttentionBackend、非一维 input_ids 及层数不匹配的 kv_pools。
    with pytest.raises(TypeError, match="AttentionBackend"):
        model(
            step_inputs.input_ids,
            position_ids=step_inputs.position_ids,
            attn_metadata=paged_meta,
            attn_backend=DENSE_EAGER_ATTENTION_BACKEND,  # type: ignore[arg-type]
            kv_pools=block_cache.kv_pools,
        )
    with pytest.raises(ValueError, match="input_ids"):
        model(
            step_inputs.input_ids.unsqueeze(0),
            position_ids=step_inputs.position_ids,
            attn_metadata=paged_meta,
            attn_backend=EAGER_ATTENTION_BACKEND,
            kv_pools=block_cache.kv_pools,
        )
    with pytest.raises(ValueError, match="kv_pools"):
        model(
            step_inputs.input_ids,
            position_ids=step_inputs.position_ids,
            attn_metadata=paged_meta,
            attn_backend=EAGER_ATTENTION_BACKEND,
            kv_pools=(),
        )


def test_runners_statically_bind_matching_attention_backends(tiny_model_config):
    paged_runner = ModelRunner(tiny_model_config, "cpu", 4)
    model = paged_runner.model
    assert paged_runner.attn_backend is EAGER_ATTENTION_BACKEND
    assert isinstance(paged_runner.attn_metadata_builder, EagerAttentionMetadataBuilder)
    assert paged_runner.attn_metadata_builder.block_size == 4
    assert (
        ModelRunner(tiny_model_config, "cpu", 4, 0, "eager").attn_backend
        is EAGER_ATTENTION_BACKEND
    )
    slot_runner = SlotRunner(model)
    lockstep_runner = LockstepRunner(model)
    assert slot_runner.attn_backend is DENSE_EAGER_ATTENTION_BACKEND
    assert isinstance(
        slot_runner.attn_metadata_builder, DenseEagerAttentionMetadataBuilder
    )
    assert lockstep_runner.attn_backend is DENSE_EAGER_ATTENTION_BACKEND
    assert isinstance(
        lockstep_runner.attn_metadata_builder, DenseEagerAttentionMetadataBuilder
    )


def test_engine_config_attention_backend_identity():
    config = EngineConfig(DenseCacheConfig(), batching_method=BatchingMethod.CONTINUOUS)
    assert config.attention_backend == "eager"
    # 默认 eager 不进入 engine_config 标识，保持历史 Record 不变
    assert str(config) == "dense-kv-cache+continuous-batching"

    flash_config = replace(config, attention_backend="flash")
    assert flash_config.attention_backend == "flash"
    assert flash_config != config
    assert str(flash_config) == "dense-kv-cache+continuous-batching+flash-attention"


def test_cli_attention_backend_and_compare_feature():
    parser = add_run_args(argparse.ArgumentParser())
    assert build_engine_config(parser.parse_args([])).attention_backend == "eager"
    args = parser.parse_args(["--attention-backend", "flash"])
    assert build_engine_config(args).attention_backend == "flash"
    with pytest.raises(SystemExit):
        parser.parse_args(["--attention-backend", "sdpa"])

    args = parser.parse_args(["--compare-feature", "attention-backend", "eager", "flash"])
    (eager_config, flash_config), description = resolve_compare_feature(args)
    assert eager_config.attention_backend == "eager"
    assert flash_config == replace(eager_config, attention_backend="flash")
    assert description == "attention-backend: eager vs flash"


def test_flash_backends_raise_clear_runtime_error_when_triton_missing(
    tiny_model_config, monkeypatch
):
    """未安装 Triton 时选择 Dense / Paged flash backend 或调用算子均给出可读
    RuntimeError。"""
    from mini_infra.model.attention import flash
    from mini_infra.model.legacy.attention import dense_flash

    monkeypatch.setattr(dense_flash, "triton", None)
    monkeypatch.setattr(flash, "triton", None)
    with pytest.raises(RuntimeError, match="需要安装 Triton"):
        get_dense_attn_backend("flash")
    with pytest.raises(RuntimeError, match="需要安装 Triton"):
        get_attn_backend("flash")
    with pytest.raises(RuntimeError, match="需要安装 Triton"):
        ModelRunner(tiny_model_config, "cpu", 4, 0, "flash")
    with pytest.raises(RuntimeError, match="需要安装 Triton"):
        SlotRunner(build_tiny_model(), 0, "flash")
    tensor = torch.zeros((1, 4, 4, 16))
    valid = torch.ones((1, 4), dtype=torch.bool)
    with pytest.raises(RuntimeError, match="需要安装 Triton"):
        dense_flash.flash_attention_forward(tensor, tensor, tensor, valid, 0)
    with pytest.raises(RuntimeError, match="需要安装 Triton"):
        flash.paged_flash_attention_forward(
            torch.zeros((2, 4, 16)),
            torch.zeros((2, 4, 4, 16)),
            torch.zeros((2, 4, 4, 16)),
            torch.tensor([0, 2]),
            torch.tensor([[1]]),
            torch.tensor([2]),
            2,
            0,
        )


def test_kernel_case_mask_specs_build_expected_geometries():
    """验证 _MaskSpec 各变体（无 Padding / 左填充 / Chunk 中间空洞）构造的 attention_mask
    几何。"""
    from mini_infra.verification.parity.compare_flash_attention import (
        _ChunkSpans,
        _KernelCase,
        _LeftPad,
        _Unpadded,
    )

    device = torch.device("cpu")

    unpadded_case = _KernelCase("unpadded", 4, 10, _Unpadded(2))
    unpadded_mask = unpadded_case.build_mask(device)
    assert unpadded_case.past_len == 6
    assert unpadded_mask.shape == (2, 10) and torch.all(unpadded_mask)

    left_pad_case = _KernelCase("left-pad", 6, 6, _LeftPad((0, 2)))
    left_pad_mask = left_pad_case.build_mask(device)
    assert left_pad_case.past_len == 0
    assert torch.equal(
        left_pad_mask,
        torch.tensor(
            [[True, True, True, True, True, True], [False, False, True, True, True, True]]
        ),
    )

    chunk_case = _KernelCase(
        "left-padded-chunk-batch",
        query_len=64,
        kv_len=320,
        mask_spec=_ChunkSpans(((256, 0), (256, 11), (180, 20), (0, 34))),
    )
    chunk_mask = chunk_case.build_mask(device)
    assert chunk_case.past_len == 256
    assert chunk_mask.shape == (4, 320)
    # 第 1 行：0..255 有效，256..266 为当前 chunk 左 padding 空洞，267..319 有效
    assert torch.all(chunk_mask[1, :256])
    assert not torch.any(chunk_mask[1, 256:267])
    assert torch.all(chunk_mask[1, 267:])
    # 第 2 行同时覆盖历史尾块未写满空洞（180..255）与当前 chunk 左 padding（256..275）
    assert torch.all(chunk_mask[2, :180])
    assert not torch.any(chunk_mask[2, 180:276])
    assert torch.all(chunk_mask[2, 276:])


def test_verification_numerics_helpers():
    from mini_infra.verification.numerics import (
        are_tensors_finite,
        is_model_parity_passed,
        logits_abs_error,
        resolve_logits_atol,
    )

    assert resolve_logits_atol("float32") == 1e-4
    assert resolve_logits_atol(torch.float32) == 1e-4
    assert resolve_logits_atol("bfloat16") == 1.0
    assert resolve_logits_atol(torch.bfloat16) == 1.0
    assert resolve_logits_atol("float32", 0.25) == 0.25
    with pytest.raises(ValueError, match="不能为负数"):
        resolve_logits_atol("float32", -0.1)

    assert are_tensors_finite((torch.tensor([1.0, -2.0]),))
    assert not are_tensors_finite((torch.tensor([1.0, float("nan")]),))
    max_err, mean_err = logits_abs_error(
        torch.tensor([1.0, 2.0], dtype=torch.bfloat16),
        torch.tensor([1.5, 2.0], dtype=torch.bfloat16),
    )
    assert max_err == pytest.approx(0.5)
    assert mean_err == pytest.approx(0.25)

    assert is_model_parity_passed(
        dtype="float32",
        is_tokens_matched=True,
        max_first_token_logit_error=5e-5,
    )
    assert not is_model_parity_passed(
        dtype="float32",
        is_tokens_matched=False,
        max_first_token_logit_error=5e-5,
    )
    assert is_model_parity_passed(
        dtype=torch.bfloat16,
        is_tokens_matched=False,
        max_first_token_logit_error=0.6,
    )
    assert not is_model_parity_passed(
        dtype=torch.bfloat16,
        is_tokens_matched=True,
        max_first_token_logit_error=0.6,
        is_logits_finite=False,
    )
