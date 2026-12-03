"""attention backend 抽象（Dense / Paged 对称协议、eager / flash 选择、EngineConfig 与 CLI 联动）的 CPU 单元测试。

flash backend 的 Triton Kernel 数值正确性需要 CUDA，见 tests/gpu/parity/test_flash_attention_parity.py。
"""

import argparse

import pytest
import torch

from mini_infra.cli.commands.run import (
    add_run_args,
    build_engine_config,
    resolve_compare_feature,
)
from mini_infra.core import DenseCacheConfig
from mini_infra.engine import BatchingMethod, EngineConfig
from mini_infra.model import (
    ATTENTION_BACKEND_KINDS,
    DENSE_EAGER_ATTENTION_BACKEND,
    PAGED_EAGER_ATTENTION_BACKEND,
    get_dense_attn_backend,
    get_paged_attn_backend,
    parse_attention_backend_kind,
)
from mini_infra.model.attention import (
    DenseEagerAttentionMetadata,
    DenseEagerAttentionMetadataBuilder,
    PagedEagerAttentionMetadata,
    PagedEagerAttentionMetadataBuilder,
    RawDenseAttentionMetadata,
    RawPagedAttentionMetadata,
)
from mini_infra.verification.smoke import build_tiny_model
from mini_infra.worker import PagedBlockCache, PagedRunner, PagedSeqInput
from mini_infra.worker.legacy import LockstepRunner, SlotRunner


def test_parse_attention_backend_kind():
    assert ATTENTION_BACKEND_KINDS == ("eager", "flash")
    for kind in ATTENTION_BACKEND_KINDS:
        assert parse_attention_backend_kind(kind) == kind
    with pytest.raises(ValueError, match="未知 attention backend"):
        parse_attention_backend_kind("sdpa")


def test_get_dense_and_paged_eager_backends_are_distinct_singletons():
    dense_backend = get_dense_attn_backend("eager")
    paged_backend = get_paged_attn_backend("eager")
    assert dense_backend is DENSE_EAGER_ATTENTION_BACKEND
    assert paged_backend is PAGED_EAGER_ATTENTION_BACKEND
    assert dense_backend is not paged_backend
    assert dense_backend.kind == "eager"
    assert paged_backend.kind == "eager"


def test_dense_eager_metadata_builder_causal_with_left_padding_and_past_len():
    """Chunked Prefill 形态：历史 past_len=3、本步 query_len=2，第 1 行左 padding 2 个位置。"""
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


def test_paged_eager_metadata_builder_decode_and_varlen_bias():
    """PagedEagerAttentionMetadataBuilder 分别对 max_query_len == 1 与 > 1 预计算预期的加性偏置与行映射。"""
    assert (
        PAGED_EAGER_ATTENTION_BACKEND.get_builder_cls()
        is PagedEagerAttentionMetadataBuilder
    )
    builder = PagedEagerAttentionMetadataBuilder(block_size=4, dtype=torch.float32)
    decode_metadata = builder.build(
        RawPagedAttentionMetadata(
            slot_mapping=torch.tensor([5, 6]),
            query_start_loc=torch.tensor([0, 1, 2]),
            block_tables=torch.tensor([[1, 2], [1, 0]]),
            context_lens=torch.tensor([5, 3]),
            max_query_len=1,
        )
    )
    assert isinstance(decode_metadata, PagedEagerAttentionMetadata)
    assert decode_metadata.max_query_len == 1
    assert decode_metadata.slot_mapping.tolist() == [5, 6]
    decode_bias = decode_metadata.attn_bias
    assert decode_bias.dtype == torch.float32
    assert decode_metadata.padded_row_indices is None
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
        RawPagedAttentionMetadata(
            slot_mapping=torch.tensor([4, 5, 8]),
            query_start_loc=torch.tensor([0, 2, 3]),
            block_tables=torch.tensor([[1, 0], [2, 0]]),
            context_lens=torch.tensor([2, 1]),
            max_query_len=2,
        )
    )
    assert varlen_metadata.max_query_len == 2
    assert varlen_metadata.attn_bias.shape == (2, 1, 2, 8)
    varlen_rows = varlen_metadata.padded_row_indices
    assert varlen_rows is not None
    assert varlen_rows.tolist() == [0, 1, 2]


def test_model_forward_and_forward_paged_reject_mismatched_backend():
    model = build_tiny_model()
    input_ids = torch.tensor([[1, 2, 3, 4]])
    dense_meta = DenseEagerAttentionMetadataBuilder(dtype=torch.float32).build(
        RawDenseAttentionMetadata(
            attention_mask=torch.ones((1, 4), dtype=torch.bool), past_len=0
        )
    )
    with pytest.raises(TypeError, match="DenseAttentionBackend"):
        model(
            input_ids,
            attn_metadata=dense_meta,
            attn_backend=PAGED_EAGER_ATTENTION_BACKEND,  # type: ignore[arg-type]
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
    runner = PagedRunner(model, 4)
    step_inputs = runner.prepare_step_inputs([PagedSeqInput([1, 2, 3], 0, [1])])
    paged_meta = runner.attn_metadata_builder.build(step_inputs.raw_attn_metadata)
    # forward_paged 拒绝非 PagedAttentionBackend 及层数不匹配的 kv_pools。
    with pytest.raises(TypeError, match="PagedAttentionBackend"):
        model.forward_paged(
            step_inputs.input_ids,
            position_ids=step_inputs.position_ids,
            attn_metadata=paged_meta,
            attn_backend=DENSE_EAGER_ATTENTION_BACKEND,  # type: ignore[arg-type]
            kv_pools=block_cache.kv_pools,
        )
    with pytest.raises(ValueError, match="kv_pools"):
        model.forward_paged(
            step_inputs.input_ids,
            position_ids=step_inputs.position_ids,
            attn_metadata=paged_meta,
            attn_backend=PAGED_EAGER_ATTENTION_BACKEND,
            kv_pools=(),
        )


def test_runners_statically_bind_matching_attention_backends():
    model = build_tiny_model()
    paged_runner = PagedRunner(model, 4)
    assert paged_runner.attn_backend is PAGED_EAGER_ATTENTION_BACKEND
    assert isinstance(
        paged_runner.attn_metadata_builder, PagedEagerAttentionMetadataBuilder
    )
    assert paged_runner.attn_metadata_builder.block_size == 4
    assert PagedRunner(model, 4, 0, "eager").attn_backend is PAGED_EAGER_ATTENTION_BACKEND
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

    flash_config = config.with_attention_backend("flash")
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
    assert flash_config == eager_config.with_attention_backend("flash")
    assert description == "attention-backend: eager vs flash"


def test_flash_backends_raise_clear_runtime_error_when_triton_missing(monkeypatch):
    """未安装 Triton 时选择 Dense / Paged flash backend 或调用算子均给出可读 RuntimeError。"""
    from mini_infra.model.attention import dense_flash, paged_flash

    monkeypatch.setattr(dense_flash, "triton", None)
    monkeypatch.setattr(paged_flash, "triton", None)
    with pytest.raises(RuntimeError, match="需要安装 Triton"):
        get_dense_attn_backend("flash")
    with pytest.raises(RuntimeError, match="需要安装 Triton"):
        get_paged_attn_backend("flash")
    with pytest.raises(RuntimeError, match="需要安装 Triton"):
        PagedRunner(build_tiny_model(), 4, 0, "flash")
    with pytest.raises(RuntimeError, match="需要安装 Triton"):
        SlotRunner(build_tiny_model(), 0, "flash")
    tensor = torch.zeros((1, 4, 4, 16))
    valid = torch.ones((1, 4), dtype=torch.bool)
    with pytest.raises(RuntimeError, match="需要安装 Triton"):
        dense_flash.flash_attention_forward(tensor, tensor, tensor, valid, 0)
    with pytest.raises(RuntimeError, match="需要安装 Triton"):
        paged_flash.paged_flash_attention_forward(
            torch.zeros((2, 4, 16)),
            torch.zeros((2, 4, 4, 16)),
            torch.zeros((2, 4, 4, 16)),
            torch.tensor([0, 2]),
            torch.tensor([[1]]),
            torch.tensor([2]),
            2,
        )


def test_kernel_case_mask_specs_build_expected_geometries():
    """验证 _MaskSpec 各变体（无 Padding / 左填充 / Chunk 中间空洞）构造的 attention_mask 几何。"""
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
    # 第 1 行对齐 chapter_09 compare_attention.py：0..255 有效，256..266 为当前 chunk 左 padding 空洞，267..319 有效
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
