"""Qwen3 流式分片权重加载、MODEL_REVISIONS 解析与 float16 精度解析的 CPU 单元测试。"""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import mini_infra.model.loader as loader_mod
from mini_infra.model import (
    DEFAULT_DRAFT_MODEL_ID,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    DEFAULT_TARGET_MODEL_ID,
    MODEL_REVISIONS,
    Qwen3Config,
    Qwen3ForCausalLM,
    load_model,
    resolve_model_directory,
)
from mini_infra.verification.parity._common import _parse_dtype
from mini_infra.verification.smoke import dense_eager_forward


def _build_reference_model() -> tuple[Qwen3Config, Qwen3ForCausalLM]:
    torch.manual_seed(123)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype="float32",
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(config).eval()
    return config, model


def _write_config(directory: Path, config: Qwen3Config) -> None:
    (directory / "config.json").write_text(json.dumps(asdict(config)), encoding="utf-8")


def _save_single_checkpoint(
    directory: Path,
    config: Qwen3Config,
    state_dict: dict[str, torch.Tensor],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _write_config(directory, config)
    save_file(state_dict, str(directory / "model.safetensors"))


def _save_sharded_checkpoint(
    directory: Path,
    config: Qwen3Config,
    state_dict: dict[str, torch.Tensor],
    *,
    num_shards: int = 2,
) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    _write_config(directory, config)
    keys = sorted(state_dict)
    shard_names: list[str] = []
    weight_map: dict[str, str] = {}
    for shard_idx in range(num_shards):
        shard_name = f"model-{shard_idx + 1:05d}-of-{num_shards:05d}.safetensors"
        shard_names.append(shard_name)
        shard_keys = keys[shard_idx::num_shards]
        shard_tensors = {k: state_dict[k] for k in shard_keys}
        save_file(shard_tensors, str(directory / shard_name))
        for key in shard_keys:
            weight_map[key] = shard_name
    index = {"metadata": {}, "weight_map": weight_map}
    (directory / "model.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )
    return shard_names


@pytest.mark.parametrize("target_dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_load_model_sharded_matches_single_file_across_dtypes(
    tmp_path: Path, target_dtype: torch.dtype
) -> None:
    config, ref_model = _build_reference_model()
    saved_state = {
        k: v.detach().clone()
        for k, v in ref_model.state_dict().items()
        if k != "lm_head.weight"
    }

    single_dir = tmp_path / "single"
    sharded_dir = tmp_path / "sharded"
    _save_single_checkpoint(single_dir, config, saved_state)
    _save_sharded_checkpoint(sharded_dir, config, saved_state, num_shards=3)

    single_model = load_model(single_dir, torch.device("cpu"), dtype=target_dtype)
    sharded_model = load_model(sharded_dir, "cpu", dtype=target_dtype)

    for model in (single_model, sharded_model):
        assert not model.training
        assert (
            model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
        )
        # inv_freq 必须保持 float32，避免低精度降级旋转频率。
        assert model.model.rotary_emb.inv_freq.dtype == torch.float32
        assert model.model.rotary_emb.inv_freq.device.type == "cpu"
        assert all(p.dtype == target_dtype for p in model.parameters())
        assert not any(p.is_meta for p in model.parameters())
        assert not any(b.is_meta for b in model.buffers())

    for key, single_tensor in single_model.state_dict().items():
        assert torch.equal(single_tensor, sharded_model.state_dict()[key])

    input_ids = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)
    with torch.inference_mode():
        single_logits, _ = dense_eager_forward(single_model, input_ids)
        sharded_logits, _ = dense_eager_forward(sharded_model, input_ids)
    assert torch.equal(single_logits, sharded_logits)


def test_load_model_sharded_with_explicit_lm_head_still_ties_weights(
    tmp_path: Path,
) -> None:
    config, ref_model = _build_reference_model()
    saved_state = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
    sharded_dir = tmp_path / "with_lm_head"
    _save_sharded_checkpoint(sharded_dir, config, saved_state, num_shards=2)

    loaded = load_model(sharded_dir, torch.device("cpu"), dtype=torch.float32)
    assert loaded.lm_head.weight.data_ptr() == loaded.model.embed_tokens.weight.data_ptr()


def test_load_model_untied_embeddings_loads_independent_lm_head(
    tmp_path: Path,
) -> None:
    torch.manual_seed(321)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype="float32",
        tie_word_embeddings=False,
    )
    ref_model = Qwen3ForCausalLM(config).eval()
    assert (
        ref_model.lm_head.weight.data_ptr()
        != ref_model.model.embed_tokens.weight.data_ptr()
    )

    saved_state = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
    single_dir = tmp_path / "untied_single"
    sharded_dir = tmp_path / "untied_sharded"
    _save_single_checkpoint(single_dir, config, saved_state)
    _save_sharded_checkpoint(sharded_dir, config, saved_state, num_shards=2)

    single_loaded = load_model(single_dir, torch.device("cpu"), dtype=torch.float32)
    sharded_loaded = load_model(sharded_dir, torch.device("cpu"), dtype=torch.float32)
    for loaded in (single_loaded, sharded_loaded):
        assert (
            loaded.lm_head.weight.data_ptr()
            != loaded.model.embed_tokens.weight.data_ptr()
        )
        assert torch.equal(loaded.lm_head.weight, ref_model.lm_head.weight)
        assert torch.equal(
            loaded.model.embed_tokens.weight, ref_model.model.embed_tokens.weight
        )

    # tie_word_embeddings=False 时缺少 lm_head.weight 必须报错
    missing_lm_head_dir = tmp_path / "untied_missing_lm_head"
    partial_state = {k: v for k, v in saved_state.items() if k != "lm_head.weight"}
    _save_single_checkpoint(missing_lm_head_dir, config, partial_state)
    with pytest.raises(RuntimeError, match="lm_head.weight"):
        load_model(missing_lm_head_dir, torch.device("cpu"))


def test_load_model_rejects_missing_shards_and_mismatched_keys(
    tmp_path: Path,
) -> None:
    config, ref_model = _build_reference_model()
    saved_state = {
        k: v.detach().clone()
        for k, v in ref_model.state_dict().items()
        if k != "lm_head.weight"
    }

    # 1. 既无单文件又无分片索引
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    _write_config(empty_dir, config)
    with pytest.raises(FileNotFoundError, match="没有找到模型权重"):
        load_model(empty_dir, torch.device("cpu"))

    # 2. 分片索引指向缺失文件
    missing_shard_dir = tmp_path / "missing_shard"
    shard_names = _save_sharded_checkpoint(
        missing_shard_dir, config, saved_state, num_shards=2
    )
    (missing_shard_dir / shard_names[1]).unlink()
    with pytest.raises(FileNotFoundError, match="缺少权重分片"):
        load_model(missing_shard_dir, torch.device("cpu"))

    # 3. 缺失参数键
    missing_key_dir = tmp_path / "missing_key"
    partial_state = dict(saved_state)
    partial_state.pop("model.norm.weight")
    _save_sharded_checkpoint(missing_key_dir, config, partial_state, num_shards=2)
    with pytest.raises(RuntimeError, match="权重名称不匹配"):
        load_model(missing_key_dir, torch.device("cpu"))

    # 4. 多余未定义键
    unexpected_key_dir = tmp_path / "unexpected_key"
    extra_state = {**saved_state, "model.extra_bias": torch.zeros(4)}
    _save_sharded_checkpoint(unexpected_key_dir, config, extra_state, num_shards=2)
    with pytest.raises(RuntimeError, match="权重名称不匹配"):
        load_model(unexpected_key_dir, torch.device("cpu"))

    # 5. 不同分片包含重复键
    dup_dir = tmp_path / "dup_key"
    dup_dir.mkdir()
    _write_config(dup_dir, config)
    save_file(saved_state, str(dup_dir / "model-00001-of-00002.safetensors"))
    save_file(
        {"model.norm.weight": saved_state["model.norm.weight"]},
        str(dup_dir / "model-00002-of-00002.safetensors"),
    )
    weight_map = dict.fromkeys(saved_state, "model-00001-of-00002.safetensors")
    weight_map["model.norm.weight"] = "model-00002-of-00002.safetensors"
    (dup_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="重复键"):
        load_model(dup_dir, torch.device("cpu"))


def test_resolve_model_directory_and_model_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert DEFAULT_DRAFT_MODEL_ID == DEFAULT_MODEL_ID == "Qwen/Qwen3-0.6B"
    assert DEFAULT_TARGET_MODEL_ID == "Qwen/Qwen3-4B"
    assert MODEL_REVISIONS[DEFAULT_MODEL_ID] == DEFAULT_MODEL_REVISION
    assert "Qwen/Qwen3-1.7B" in MODEL_REVISIONS
    assert "Qwen/Qwen3-4B" in MODEL_REVISIONS

    # 本地目录直接返回绝对路径，不触发下载
    def fail_download(**_kwargs: object) -> str:
        raise AssertionError("本地目录不应调用 snapshot_download")

    monkeypatch.setattr(loader_mod, "snapshot_download", fail_download)
    assert resolve_model_directory(str(tmp_path)) == str(tmp_path.resolve())

    # 远程内置模型 revision=None 时自动查 MODEL_REVISIONS，且包含分片下载 pattern
    captured_calls: list[dict[str, object]] = []

    def fake_download(**kwargs: object) -> str:
        captured_calls.append(dict(kwargs))
        return "/fake/cache/path"

    monkeypatch.setattr(loader_mod, "snapshot_download", fake_download)
    assert resolve_model_directory("Qwen/Qwen3-4B") == "/fake/cache/path"
    assert len(captured_calls) == 1
    call = captured_calls[0]
    assert call["repo_id"] == "Qwen/Qwen3-4B"
    assert call["revision"] == MODEL_REVISIONS["Qwen/Qwen3-4B"]
    patterns = call["allow_patterns"]
    assert isinstance(patterns, list)
    assert "model.safetensors" in patterns
    assert "model.safetensors.index.json" in patterns
    assert "model-*.safetensors" in patterns

    # 显式 revision 覆盖内置表
    resolve_model_directory("Qwen/Qwen3-4B", revision="custom-rev")
    assert captured_calls[-1]["revision"] == "custom-rev"

    # 未知远端模型未指定 revision 必须报错
    with pytest.raises(ValueError, match="必须显式提供固定 revision"):
        resolve_model_directory("org/unknown-model")


def test_parity_common_parse_dtype_supports_float16() -> None:
    assert _parse_dtype("float32") is torch.float32
    assert _parse_dtype("float16") is torch.float16
    assert _parse_dtype("bfloat16") is torch.bfloat16
