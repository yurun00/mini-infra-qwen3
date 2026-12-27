"""GPU 测试：Triton FlashAttention backend 与 eager baseline 的 Kernel 级与真实模型级数值
对齐。

包含：
1. Kernel 级（无需权重）：float32 / bfloat16 下 Full Prefill、非整 Tile、Chunked Prefill、
   左 Padding Batch、Decode
   与 MHA / 小 head_dim 形状，对照 float32 eager Reference；
2. 模型级（需权重）：float32 下 Lockstep / Paged chunked-prefill 两条路径 eager 与 flash
   的 Greedy Token 100% 一致且 Logits 误差 <= 1e-4（直接调用 + CLI）。

运行：pytest tests/gpu/parity/test_flash_attention_parity.py
"""

from __future__ import annotations

import pytest
import torch

from mini_infra.cli import main
from mini_infra.engine import Qwen3Tokenizer
from mini_infra.model import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    ModelConfig,
    Qwen3Config,
    resolve_model_directory,
)
from mini_infra.model.legacy import (
    RawDenseAttentionMetadata,
    get_dense_attn_backend,
)
from mini_infra.verification.parity.compare_flash_attention import (
    DEFAULT_PROMPTS,
    run_compare_flash_attention_model,
    run_kernel_cases,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU"),
]


def _attention_config(num_heads: int, num_kv_heads: int, head_dim: int) -> Qwen3Config:
    return Qwen3Config(
        vocab_size=16,
        hidden_size=num_heads * head_dim,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype="float32",
        tie_word_embeddings=True,
    )


@pytest.mark.parametrize(
    ("dtype", "atol"), [(torch.float32, 1e-5), (torch.bfloat16, 3e-2)]
)
@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads", "head_dim"), [(16, 8, 128), (4, 4, 64)]
)
def test_flash_kernel_matches_eager_reference(
    dtype: torch.dtype, atol: float, num_heads: int, num_kv_heads: int, head_dim: int
) -> None:
    rows = run_kernel_cases(
        _attention_config(num_heads, num_kv_heads, head_dim), torch.device("cuda"), dtype
    )
    for row in rows:
        assert row["is_finite"], row["name"]
        assert row["max_abs_error"] <= atol, row


def test_flash_kernel_zeroes_padding_query_rows() -> None:
    """padding Query 行输出置 0，有效行不受影响；整块左 padding 不产生 NaN。"""
    device = torch.device("cuda")
    flash = get_dense_attn_backend("flash")
    query = torch.randn((2, 4, 80, 64), device=device)
    key = torch.randn((2, 2, 80, 64), device=device)
    value = torch.randn((2, 2, 80, 64), device=device)
    attention_mask = torch.ones((2, 80), dtype=torch.bool, device=device)
    attention_mask[1, :70] = False  # 跨越多个 BLOCK_N 的左 padding
    with torch.inference_mode():
        output = flash.forward(
            query,
            key,
            value,
            flash.get_builder_cls()(query.dtype).build(
                RawDenseAttentionMetadata(attention_mask=attention_mask, past_len=0)
            ),
            0.125,
        )
    output = output.view(2, 80, 4, 64)
    assert torch.isfinite(output).all()
    assert torch.all(output[1, :70] == 0)
    assert torch.any(output[1, 70:] != 0)


def test_flash_kernel_rejects_invalid_inputs() -> None:
    from mini_infra.model.attention.flash import paged_flash_attention_forward
    from mini_infra.model.legacy.attention.dense_flash import flash_attention_forward

    device = torch.device("cuda")
    query = torch.randn((1, 4, 8, 48), device=device)
    key = torch.randn((1, 2, 8, 48), device=device)
    valid = torch.ones((1, 8), dtype=torch.bool, device=device)
    with pytest.raises(ValueError, match="head_dim"):
        flash_attention_forward(query, key, key, valid, 0)
    cpu = torch.randn((1, 4, 8, 64))
    with pytest.raises(RuntimeError, match="CUDA"):
        flash_attention_forward(cpu, cpu, cpu, valid.cpu(), 0)
    with pytest.raises(ValueError, match="head_dim"):
        paged_flash_attention_forward(
            torch.randn((2, 4, 48), device=device),
            torch.randn((2, 4, 2, 48), device=device),
            torch.randn((2, 4, 2, 48), device=device),
            torch.tensor([0, 2], device=device),
            torch.tensor([[1]], device=device),
            torch.tensor([2], device=device),
            2,
            0,
        )
    with pytest.raises(ValueError, match="num_decode_seqs"):
        paged_flash_attention_forward(
            torch.randn((2, 4, 64), device=device),
            torch.randn((2, 4, 2, 64), device=device),
            torch.randn((2, 4, 2, 64), device=device),
            torch.tensor([0, 2], device=device),
            torch.tensor([[1]], device=device),
            torch.tensor([2], device=device),
            2,
            2,
        )
    with pytest.raises(ValueError, match="query Token 总数"):
        paged_flash_attention_forward(
            torch.randn((3, 4, 64), device=device),
            torch.randn((2, 4, 2, 64), device=device),
            torch.randn((2, 4, 2, 64), device=device),
            torch.tensor([0, 1, 3], device=device),
            torch.tensor([[1], [1]], device=device),
            torch.tensor([1, 2], device=device),
            2,
            2,
        )
    # 3D out 校验（形状、dtype、device、连续性）
    valid_q = torch.randn((2, 4, 64), device=device)
    valid_kv = torch.randn((2, 4, 2, 64), device=device)
    valid_qsl = torch.tensor([0, 2], device=device)
    valid_bt = torch.tensor([[1]], device=device)
    valid_ctx = torch.tensor([2], device=device)
    with pytest.raises(ValueError, match="out 应为"):
        paged_flash_attention_forward(
            valid_q,
            valid_kv,
            valid_kv,
            valid_qsl,
            valid_bt,
            valid_ctx,
            2,
            0,
            out=torch.empty((3, 4, 64), device=device),
        )
    with pytest.raises(ValueError, match="out dtype"):
        paged_flash_attention_forward(
            valid_q,
            valid_kv,
            valid_kv,
            valid_qsl,
            valid_bt,
            valid_ctx,
            2,
            0,
            out=torch.empty((2, 4, 64), device=device, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="out 设备"):
        paged_flash_attention_forward(
            valid_q,
            valid_kv,
            valid_kv,
            valid_qsl,
            valid_bt,
            valid_ctx,
            2,
            0,
            out=torch.empty((2, 4, 64), device="cpu"),
        )
    with pytest.raises(ValueError, match="contiguous"):
        paged_flash_attention_forward(
            valid_q,
            valid_kv,
            valid_kv,
            valid_qsl,
            valid_bt,
            valid_ctx,
            2,
            0,
            out=torch.empty((4, 2, 64), device=device).transpose(0, 1),
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["decode-single", "decode-split-kv", "prefill", "mixed"])
def test_flash_attention_backend_out_buffer_zero_copy_and_sentinel_isolation(
    dtype: torch.dtype, mode: str
) -> None:
    """FlashAttentionBackend.forward(..., out=) 在全部通路零拷贝直写且不污染哨兵区间。"""
    from mini_infra.model.attention import RawAttentionMetadata, get_attn_backend

    device = torch.device("cuda")
    flash = get_attn_backend("flash")
    block_size = 16
    num_heads, num_kv_heads, head_dim = 8, 2, 64
    out_dim = num_heads * head_dim
    scaling = head_dim**-0.5

    if mode == "decode-single":
        slot_mapping = torch.tensor([16 + 5, 32 + 3], device=device)
        query_start_loc = torch.tensor([0, 1, 2], device=device)
        block_tables = torch.tensor([[1], [2]], device=device)
        context_lens = torch.tensor([6, 4], device=device)
        max_query_len, num_decode_seqs, num_blocks = 1, 2, 4
    elif mode == "decode-split-kv":
        # base_ctas = 1 * 2 < 64 且 max_context_capacity = 288 >= 256 -> 触发 Split-KV
        slot_mapping = torch.tensor([18 * block_size + 3], device=device)
        query_start_loc = torch.tensor([0, 1], device=device)
        block_tables = torch.arange(1, 19, device=device).unsqueeze(0)
        context_lens = torch.tensor([17 * block_size + 4], device=device)
        max_query_len, num_decode_seqs, num_blocks = 1, 1, 20
    elif mode == "prefill":
        slot_mapping = torch.tensor([16, 17, 18, 32, 33], device=device)
        query_start_loc = torch.tensor([0, 3, 5], device=device)
        block_tables = torch.tensor([[1], [2]], device=device)
        context_lens = torch.tensor([3, 2], device=device)
        max_query_len, num_decode_seqs, num_blocks = 3, 0, 4
    else:
        # MIXED: 前 2 条单 Token Decode + 后 1 条变长 Prefill（q_len=4）
        slot_mapping = torch.tensor([16 + 4, 32 + 2, 48, 49, 50, 51], device=device)
        query_start_loc = torch.tensor([0, 1, 2, 6], device=device)
        block_tables = torch.tensor([[1], [2], [3]], device=device)
        context_lens = torch.tensor([5, 3, 4], device=device)
        max_query_len, num_decode_seqs, num_blocks = 4, 2, 5

    num_tokens = slot_mapping.shape[0]
    generator = torch.Generator(device=device).manual_seed(123)
    query = torch.randn(
        (num_tokens, num_heads, head_dim), device=device, dtype=dtype, generator=generator
    )
    key = torch.randn(
        (num_tokens, num_kv_heads, head_dim),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    value = torch.randn(
        (num_tokens, num_kv_heads, head_dim),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    base_k = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_dim),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    base_v = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_dim),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    attn_meta = flash.get_builder_cls()(
        block_size=block_size, dtype=dtype, num_kv_heads=num_kv_heads
    ).build(
        RawAttentionMetadata(
            slot_mapping=slot_mapping,
            query_start_loc=query_start_loc,
            block_tables=block_tables,
            context_lens=context_lens,
            max_query_len=max_query_len,
            num_decode_seqs=num_decode_seqs,
        )
    )

    ref_pool = (base_k.clone(), base_v.clone())
    out_pool = (base_k.clone(), base_v.clone())
    sentinel = -512.0
    backing = torch.full((num_tokens + 5, out_dim), sentinel, device=device, dtype=dtype)
    out_slice = backing[:num_tokens]

    with torch.inference_mode():
        expected = flash.forward(query, key, value, ref_pool, attn_meta, scaling)
        actual = flash.forward(
            query, key, value, out_pool, attn_meta, scaling, out=out_slice
        )

    assert actual is out_slice
    assert actual.data_ptr() == backing.data_ptr()
    assert torch.equal(actual, expected)
    assert torch.all(backing[num_tokens:] == sentinel)
    assert torch.equal(out_pool[0], ref_pool[0])
    assert torch.equal(out_pool[1], ref_pool[1])


def test_flash_attention_backend_rejects_invalid_out_without_polluting_kv_pool() -> None:
    """FlashAttentionBackend.forward 在写池前拒绝非法 out，不污染 physical block pool。"""
    from mini_infra.model.attention import RawAttentionMetadata, get_attn_backend

    device = torch.device("cuda")
    flash = get_attn_backend("flash")
    query = torch.randn((2, 4, 64), device=device)
    key = torch.randn((2, 2, 64), device=device)
    value = torch.randn((2, 2, 64), device=device)
    kv_pool = (
        torch.zeros((2, 4, 2, 64), device=device),
        torch.zeros((2, 4, 2, 64), device=device),
    )
    attn_meta = flash.get_builder_cls()(
        block_size=4, dtype=torch.float32, num_kv_heads=2
    ).build(
        RawAttentionMetadata(
            slot_mapping=torch.tensor([4, 5], device=device),
            query_start_loc=torch.tensor([0, 2], device=device),
            block_tables=torch.tensor([[1]], device=device),
            context_lens=torch.tensor([2], device=device),
            max_query_len=2,
            num_decode_seqs=0,
        )
    )
    with pytest.raises(ValueError, match="out 设备"):
        flash.forward(
            query,
            key,
            value,
            kv_pool,
            attn_meta,
            0.125,
            out=torch.empty((2, 256), device="cpu"),
        )
    assert torch.count_nonzero(kv_pool[0]) == 0
    assert torch.count_nonzero(kv_pool[1]) == 0


def test_compare_flash_attention_model_direct() -> None:
    """float32 真实权重：三条引擎路径（含 ragged-batch 混批分流）eager 与 flash 的 Token
    完全一致且误差 <= 1e-4。"""
    model_dir = resolve_model_directory(DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION)
    tokenizer = Qwen3Tokenizer(model_dir)
    model_config = ModelConfig.from_pretrained(model_dir, dtype="float32")
    sequences = [tokenizer.encode_chat_prompt(prompt) for prompt in DEFAULT_PROMPTS]

    rows = run_compare_flash_attention_model(
        model_config,
        torch.device("cuda"),
        sequences,
        max_new_tokens=6,
        eos_token_id=tokenizer.eos_token_id,
        token_budget=16,
        block_size=4,
        max_running_requests=2,
    )
    assert len(rows) == 3
    for row in rows:
        assert row["is_logits_finite"], row["engine_config"]
        assert row["tokens_match"], row["engine_config"]
        assert row["max_logit_error"] <= 1e-4, row


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_compare_flash_attention_cli(dtype: str) -> None:
    exit_code = main(
        ["verify", "flash-attention", "--max-new-tokens", "4", "--dtype", dtype]
    )
    assert exit_code == 0
