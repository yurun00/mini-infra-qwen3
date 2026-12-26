"""Stage 1 单元测试：Speculative Decoding 单步开销微基准（纯 CPU）。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

from mini_infra.model import Qwen3Config, Qwen3ForCausalLM
from mini_infra.verification.smoke import save_model_dir
from mini_infra.worker import open_resource_pool


def _load_step_cost_script() -> ModuleType:
    module_name = "spec_step_cost_script"
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    script_path = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "benchmark"
        / "speculative_step_cost.py"
    )
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_speculative_step_cost_microbenchmark_cpu(
    diverse_model_config, small_draft_model_config
):
    mod = _load_step_cost_script()
    prompt_ids = [1, 3, 5, 7, 9, 11]
    with open_resource_pool():
        result = mod.run_speculative_step_cost_benchmark(
            diverse_model_config,
            small_draft_model_config,
            "cpu",
            prompt_ids,
            draft_lengths=(1, 2, 4),
            warmup=1,
            repeats=3,
            block_size=4,
            attention_backend="eager",
            prompt_text="demo prompt",
        )
    assert result.prompt_tokens == len(prompt_ids)
    assert result.draft_lengths == (1, 2, 4)
    assert result.target_single_token.wall_ms.mean > 0.0
    assert result.draft_single_token.wall_ms.mean > 0.0
    assert result.draft_to_target_ratio == pytest.approx(
        result.draft_single_token.wall_ms.mean / result.target_single_token.wall_ms.mean
    )
    assert len(result.verification) == 3

    t_target = result.target_single_token.wall_ms.mean
    t_draft = result.draft_single_token.wall_ms.mean
    for k, entry in zip((1, 2, 4), result.verification):
        assert entry.draft_length == k
        assert entry.target_query_tokens == k + 1
        assert entry.estimated_draft_proposal_ms == pytest.approx(k * t_draft)
        assert entry.estimated_round_ms_without_control == pytest.approx(
            k * t_draft + entry.target_block_ms.wall_ms.mean
        )
        assert entry.break_even_tokens_per_round == pytest.approx(
            entry.estimated_round_ms_without_control / t_target
        )
        assert entry.break_even_accepted_tokens == pytest.approx(
            max(0.0, entry.break_even_tokens_per_round - 1.0)
        )
        assert entry.break_even_acceptance_rate == pytest.approx(
            entry.break_even_accepted_tokens / k
        )

    payload = result.to_dict()
    json.dumps(payload)
    assert payload["config"]["prompt"] == "demo prompt"
    table = mod.format_speculative_step_cost_table(result)
    assert "Target q=1" in table
    assert "Draft  q=1" in table
    assert "be_acc_rate" in table


def test_speculative_step_cost_validation(
    diverse_model, diverse_model_config, small_draft_model_config, tmp_path
):
    mod = _load_step_cost_script()
    torch.manual_seed(99)
    wrong_vocab_cfg = Qwen3Config(
        vocab_size=diverse_model.config.vocab_size + 5,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype="float32",
        tie_word_embeddings=False,
    )
    wrong_vocab_draft_config = save_model_dir(
        Qwen3ForCausalLM(wrong_vocab_cfg).eval(), tmp_path / "wrong_vocab_draft"
    )

    with pytest.raises(ValueError, match="prompt_ids 不能为空"):
        mod.run_speculative_step_cost_benchmark(
            diverse_model_config, small_draft_model_config, "cpu", []
        )
    with pytest.raises(ValueError, match="draft_lengths"):
        mod.run_speculative_step_cost_benchmark(
            diverse_model_config,
            small_draft_model_config,
            "cpu",
            [1, 2],
            draft_lengths=(0,),
        )
    with pytest.raises(ValueError, match="warmup"):
        mod.run_speculative_step_cost_benchmark(
            diverse_model_config, small_draft_model_config, "cpu", [1, 2], warmup=-1
        )
    with pytest.raises(ValueError, match="repeats"):
        mod.run_speculative_step_cost_benchmark(
            diverse_model_config, small_draft_model_config, "cpu", [1, 2], repeats=0
        )
    with pytest.raises(ValueError, match="词表大小不一致"):
        mod.run_speculative_step_cost_benchmark(
            diverse_model_config, wrong_vocab_draft_config, "cpu", [1, 2]
        )
    with pytest.raises(ValueError, match="仅支持 CUDA"):
        mod.run_speculative_step_cost_benchmark(
            diverse_model_config,
            small_draft_model_config,
            "cpu",
            [1, 2],
            cudagraph_mode="full-decode",
        )

    # 默认不传 resource_pool 时内部自管生命周期也能正常执行
    standalone = mod.run_speculative_step_cost_benchmark(
        diverse_model_config,
        small_draft_model_config,
        "cpu",
        [1, 2, 3],
        draft_lengths=(1,),
        warmup=0,
        repeats=1,
        block_size=4,
    )
    assert len(standalone.verification) == 1


def test_speculative_step_cost_script_parse_args():
    mod = _load_step_cost_script()

    defaults = mod.parse_args([])
    assert defaults.draft_lengths == [1, 2, 4, 8]
    assert defaults.dtype == "float16"
    assert defaults.attention_backend == "flash"
    assert defaults.cudagraph_mode == "none"

    parsed = mod.parse_args(
        [
            "--draft-lengths",
            "1",
            "4",
            "--dtype",
            "bfloat16",
            "--attention-backend",
            "eager",
            "--cudagraph-mode",
            "full-and-piecewise",
        ]
    )
    assert parsed.draft_lengths == [1, 4]
    assert parsed.dtype == "bfloat16"
    assert parsed.attention_backend == "eager"
    assert parsed.cudagraph_mode == "full-and-piecewise"
    assert mod._cuda_memory_snapshot(torch.device("cpu")) == {}
