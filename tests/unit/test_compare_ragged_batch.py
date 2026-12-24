"""CPU 单元测试：chunked-prefill 与 ragged-batch 输出、首 Token Logits 误差与混批轨迹比
对。"""

import json
from unittest.mock import patch

import pytest

from mini_infra.verification.parity.compare_ragged_batch import (
    DEFAULT_ARRIVALS,
    DEFAULT_BUDGETS,
    DEFAULT_PROMPTS,
    execute_compare_ragged_batch,
    run_compare_ragged_batch,
)


def test_run_compare_ragged_batch_on_cpu(diverse_model_config, tmp_path):
    """在 CPU 上用 diverse_model_config 验证 chunked-prefill 与 ragged-batch 输出、
    首 Token Logits 误差与混批轨迹。"""
    sequences = [
        [1, 2, 3, 4],
        [
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
        ],  # 长度 14 > token_budget=8，必然拆成多个 chunk 并与在途 Decode 混批
        [19, 20, 21, 22, 23],
        [24, 25, 26],
    ]
    budgets = [6, 6, 6, 2]
    arrivals = [0.0, 0.1, 0.1, 0.1]
    out_file = tmp_path / "compare_ragged_batch_result.json"

    result = run_compare_ragged_batch(
        model_config=diverse_model_config,
        device="cpu",
        sequences=sequences,
        budgets=budgets,
        arrivals=arrivals,
        eos_token_id=-1,
        token_budget=8,
        block_size=4,
        max_running_requests=4,
        output=str(out_file),
    )

    assert result["tokens_match"] is True
    assert result["chunked_token_ids"] == result["ragged_token_ids"]
    assert len(result["ragged_token_ids"]) == 4
    assert result["prompt_token_lengths"] == [len(seq) for seq in sequences]

    assert set(result["per_request_first_token_logit_error"]) == {"0", "1", "2", "3"}
    assert result["max_first_token_logit_error"] <= 1e-4

    assert result["chunked_metrics"]["num_mixed_steps"] == 0
    assert result["ragged_metrics"]["num_mixed_steps"] > 0
    assert result["ragged_metrics"]["num_oversize_prefill_steps"] == 0
    assert result["ragged_metrics"]["max_prefill_step_tokens"] <= 8
    assert result["ragged_metrics"]["padding_efficiency"] == pytest.approx(1.0)
    assert any(step["phase"] == "mixed" for step in result["ragged_trace"])
    assert all(step["num_scheduled_tokens"] <= 8 for step in result["ragged_trace"])

    assert out_file.exists()
    with out_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    assert "environment" in data
    assert "result" in data
    assert data["result"]["tokens_match"] is True
    assert data["result"]["max_first_token_logit_error"] <= 1e-4


def test_execute_compare_ragged_batch_validations():
    """验证非法参数在执行前被拦截。"""
    with pytest.raises(ValueError, match="max_new_tokens 至少为 2"):
        execute_compare_ragged_batch(max_new_tokens=1)

    with pytest.raises(ValueError, match="max_running_requests 必须大于 0"):
        execute_compare_ragged_batch(max_running_requests=0)

    with pytest.raises(ValueError, match="token_budget 不能小于 max_running_requests"):
        execute_compare_ragged_batch(token_budget=3, max_running_requests=4)

    with pytest.raises(ValueError, match="block_size 必须大于 0"):
        execute_compare_ragged_batch(block_size=0)

    with pytest.raises(ValueError, match="logits_atol 不能为负数"):
        execute_compare_ragged_batch(logits_atol=-1e-4)

    with (
        patch("torch.cuda.is_available", return_value=False),
        pytest.raises(RuntimeError, match="需要可用的 NVIDIA GPU"),
    ):
        execute_compare_ragged_batch()


def test_default_constants():
    """验证默认负载包含 4 条错峰到达、长短悬殊的请求。"""
    assert len(DEFAULT_PROMPTS) == 4
    assert len(DEFAULT_BUDGETS) == 4
    assert len(DEFAULT_ARRIVALS) == 4
    assert DEFAULT_ARRIVALS == [0.0, 1.0, 1.0, 1.0]
    assert len(DEFAULT_PROMPTS[1]) > len(DEFAULT_PROMPTS[0]) * 4
