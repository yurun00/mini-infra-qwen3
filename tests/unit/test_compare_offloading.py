"""CPU 单元测试：compare_offloading 三场景汇总、全步 Logits Parity 与 CLI 注册校验。"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from mini_infra.cli import build_parser
from mini_infra.verification.numerics import FLOAT32_LOGITS_ATOL
from mini_infra.verification.parity.compare_offloading import (
    execute_compare_offloading,
    run_compare_offloading,
)


def test_run_compare_offloading_on_cpu(diverse_model_config, tmp_path):
    """CPU tiny 模型验证三场景（sync_load / async_load / preemption L2 recovery）与
    JSON 输出。"""
    shared_prefix = [3, 5, 7, 11, 13, 17, 19, 23]  # block_size=4 下恰为 2 个满块
    out_file = tmp_path / "compare_offloading.json"

    result = run_compare_offloading(
        diverse_model_config,
        "cpu",
        shared_seq_a=[*shared_prefix, 29],
        shared_seq_c=[*shared_prefix, 61],
        evictor_seq=list(range(40, 69)),  # 29 Token = 8 块，覆盖 filler(2) + seq_c(3)
        filler_seq=[71, 72, 73],
        preempt_seqs=(
            [3, 5, 7, 11, 13, 17, 19, 23, 29, 31],
            [37, 41, 43, 47, 53, 59, 61, 67, 71, 73],
        ),
        max_new_tokens=3,
        token_budget=16,
        block_size=4,
        num_cpu_blocks=16,
        eos_token_id=-1,
        output=str(out_file),
    )

    assert result["all_tokens_match"] is True
    assert result["max_first_token_logit_error"] <= FLOAT32_LOGITS_ATOL
    assert result["max_all_steps_logit_error"] <= FLOAT32_LOGITS_ATOL

    sync_case = result["scenarios"]["l1_eviction_sync_load"]
    assert sync_case["tokens_match"] is True
    assert sync_case["is_logits_finite"] is True
    assert sync_case["per_request_initial_external_cache_hit_tokens"] == [0, 0, 8]
    assert sync_case["offloading_metrics"]["initial_offload_hit_tokens"] == 8
    assert sync_case["offloading_metrics"]["num_sync_load_jobs"] >= 1
    assert sync_case["offloading_metrics"]["num_loaded_blocks"] >= 2
    assert sync_case["offloading_metrics"]["transfer_backend"] == "torch_copy"

    async_case = result["scenarios"]["l1_eviction_async_load"]
    assert async_case["tokens_match"] is True
    assert async_case["is_logits_finite"] is True
    assert async_case["per_request_initial_external_cache_hit_tokens"] == [0, 0, 0, 8]
    assert async_case["offloading_metrics"]["initial_offload_hit_tokens"] == 8
    assert async_case["offloading_metrics"]["num_async_load_jobs"] >= 1
    assert async_case["offloading_metrics"]["num_overlapped_steps"] >= 1

    preempt_case = result["scenarios"]["preemption_l2_recovery"]
    assert preempt_case["tokens_match"] is True
    assert preempt_case["is_logits_finite"] is True
    assert preempt_case["num_preemptions"] >= 1
    assert preempt_case["offloading_metrics"]["num_stored_blocks"] >= 4
    assert preempt_case["offloading_metrics"]["num_loaded_blocks"] >= 1

    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["result"]["all_tokens_match"] is True


def test_execute_compare_offloading_validations_and_cli_registration():
    with pytest.raises(ValueError, match="max_new_tokens 必须大于 0"):
        execute_compare_offloading(max_new_tokens=0)
    with pytest.raises(ValueError, match="token_budget 至少为 2"):
        execute_compare_offloading(token_budget=1)
    with pytest.raises(ValueError, match="block_size 必须大于 0"):
        execute_compare_offloading(block_size=0)
    with pytest.raises(ValueError, match="num_cpu_blocks 必须大于 0"):
        execute_compare_offloading(num_cpu_blocks=0)
    with pytest.raises(ValueError, match="logits_atol 不能为负数"):
        execute_compare_offloading(logits_atol=-0.1)
    with (
        patch("torch.cuda.is_available", return_value=False),
        pytest.raises(RuntimeError, match="需要可用的 NVIDIA GPU"),
    ):
        execute_compare_offloading()

    parser = build_parser()
    parsed = parser.parse_args(
        [
            "verify",
            "offloading",
            "--attention-backend",
            "flash",
            "--cudagraph-mode",
            "full-and-piecewise",
            "--num-cpu-blocks",
            "32",
            "--dtype",
            "bfloat16",
        ]
    )
    assert parsed.attention_backend == "flash"
    assert parsed.cudagraph_mode == "full-and-piecewise"
    assert parsed.num_cpu_blocks == 32
    assert parsed.dtype == "bfloat16"
