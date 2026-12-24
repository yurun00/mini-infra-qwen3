"""Qwen3 模型目录解析与 safetensors 流式权重加载（支持单文件与分片权重）。

将文件 / 网络 I/O（Hugging Face Hub 下载、磁盘权重读取与设备搬运）与 qwen3.py 的纯张量计算
图解耦；构造模型壳于 meta device 并逐片流式搬运至目标设备与 dtype，消除大模型加载期的双倍
CPU/GPU 内存峰值。
"""

import json
from collections.abc import Iterator
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from mini_infra.model.config import (
    MODEL_REVISIONS,
    Qwen3Config,
    model_dtype_from_config,
)
from mini_infra.model.layers import RotaryEmbedding
from mini_infra.model.qwen3 import Qwen3ForCausalLM

_SUPPORTED_MODEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def resolve_model_directory(model_name_or_path: str, revision: str | None = None) -> str:
    """返回本地模型目录；本地路径不存在时从 Hugging Face Hub 下载固定 revision。"""
    local_path = Path(model_name_or_path).expanduser()
    if local_path.is_dir():
        return str(local_path.resolve())

    resolved_revision = (
        revision if revision is not None else MODEL_REVISIONS.get(model_name_or_path)
    )
    if resolved_revision is None:
        supported = ", ".join(sorted(MODEL_REVISIONS))
        raise ValueError(
            f"远端模型 '{model_name_or_path}' 必须显式提供固定 revision；"
            f"已内置 revision 的模型: {supported}"
        )

    return snapshot_download(
        repo_id=model_name_or_path,
        revision=resolved_revision,
        max_workers=2,
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "model-*.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "merges.txt",
            "vocab.json",
        ],
    )


def _resolve_weight_files(model_directory: Path) -> list[Path]:
    """解析目录中的单文件 safetensors 或按 model.safetensors.index.json 分片的权重
    文件。"""
    single_file = model_directory / "model.safetensors"
    if single_file.is_file():
        return [single_file]

    index_path = model_directory / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(
            "没有找到模型权重（model.safetensors 或 model.safetensors.index.json）: "
            + str(model_directory)
        )
    with index_path.open("r", encoding="utf-8") as file:
        index = json.load(file)
    shard_names = sorted(set(index["weight_map"].values()))
    shard_paths = [model_directory / name for name in shard_names]
    missing_shards = [str(path) for path in shard_paths if not path.is_file()]
    if missing_shards:
        raise FileNotFoundError("缺少权重分片: " + ", ".join(missing_shards))
    return shard_paths


def _iter_weight_shards(model_directory: Path) -> Iterator[dict[str, torch.Tensor]]:
    """逐片从磁盘读取 safetensors 权重字典（调用方逐片消费以控制内存峰值）。"""
    for weight_path in _resolve_weight_files(model_directory):
        yield load_file(str(weight_path), device="cpu")


def load_model(
    model_directory: str | Path,
    device: torch.device | str,
    dtype: torch.dtype | None = None,
) -> Qwen3ForCausalLM:
    """从本地目录的单文件或分片 safetensors 流式构造并加载 Qwen3ForCausalLM（eval
    态）。"""
    directory = Path(model_directory)
    config = Qwen3Config.from_model_directory(directory)
    model_dtype = model_dtype_from_config(config) if dtype is None else dtype
    if model_dtype not in _SUPPORTED_MODEL_DTYPES:
        raise ValueError("不支持的模型 dtype: " + str(model_dtype))

    target_device = torch.device(device)
    # 在 meta device 构造零内存占用的模型壳，逐片转目标 dtype / device 并经
    # assign=True 挂入。
    with torch.device("meta"):
        model = Qwen3ForCausalLM(config)

    expected_keys = (
        set(model.state_dict()) - {"lm_head.weight"}
        if config.tie_word_embeddings
        else set(model.state_dict())
    )
    loaded_keys: set[str] = set()
    unexpected_keys: set[str] = set()

    for shard in _iter_weight_shards(directory):
        prepared: dict[str, torch.Tensor] = {}
        for key in list(shard):
            tensor = shard.pop(key)
            if key in loaded_keys:
                raise RuntimeError(f"权重分片存在重复键: {key}")
            prepared[key] = tensor.to(device=target_device, dtype=model_dtype)
        load_result = model.load_state_dict(prepared, strict=False, assign=True)
        unexpected_keys.update(load_result.unexpected_keys)
        loaded_keys.update(prepared)
        del prepared, shard

    missing_keys = expected_keys - loaded_keys
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            "权重名称不匹配，missing="
            + str(sorted(missing_keys))
            + ", unexpected="
            + str(sorted(unexpected_keys))
        )

    if config.tie_word_embeddings:
        model.tie_weights()
    # 非持久化 buffer（inv_freq）在目标设备上以 float32 实体化，避免低精度降级旋转频率。
    model.model.rotary_emb = RotaryEmbedding(config.head_dim, config.rope_theta).to(
        device=target_device
    )
    assert not any(param.is_meta for param in model.parameters())
    assert not any(buf.is_meta for buf in model.buffers())
    model.eval()
    return model


__all__ = [
    "load_model",
    "resolve_model_directory",
]
