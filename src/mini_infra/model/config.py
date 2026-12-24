"""Qwen3 模型配置与基础常量。"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch

DEFAULT_MODEL_ID = "Qwen/Qwen3-0.6B"
DEFAULT_MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DEFAULT_TARGET_MODEL_ID = "Qwen/Qwen3-4B"
DEFAULT_DRAFT_MODEL_ID = DEFAULT_MODEL_ID
MODEL_REVISIONS: dict[str, str] = {
    "Qwen/Qwen3-0.6B": DEFAULT_MODEL_REVISION,
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
}


_MODEL_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


@dataclass(frozen=True)
class Qwen3Config:
    """Qwen3 模型结构配置参数（不可变值对象）。"""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    torch_dtype: str
    tie_word_embeddings: bool

    @classmethod
    def from_model_directory(cls, model_directory: str | Path) -> "Qwen3Config":
        config_path = Path(model_directory) / "config.json"
        with config_path.open("r", encoding="utf-8") as file:
            raw_config = json.load(file)

        config = cls(
            vocab_size=raw_config["vocab_size"],
            hidden_size=raw_config["hidden_size"],
            intermediate_size=raw_config["intermediate_size"],
            num_hidden_layers=raw_config["num_hidden_layers"],
            num_attention_heads=raw_config["num_attention_heads"],
            num_key_value_heads=raw_config["num_key_value_heads"],
            head_dim=raw_config["head_dim"],
            rms_norm_eps=raw_config["rms_norm_eps"],
            rope_theta=raw_config["rope_theta"],
            torch_dtype=raw_config.get("torch_dtype", "bfloat16"),
            tie_word_embeddings=raw_config.get("tie_word_embeddings", True),
        )
        config.validate()
        return config

    def validate(self) -> None:
        """尽早拒绝本期尚未覆盖的模型变体，避免静默地产生错误结果。"""
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("Attention 头数必须能被 KV 头数整除")


def model_dtype_from_config(config: Qwen3Config) -> torch.dtype:
    """把配置文件中的 dtype 名称转换为 PyTorch dtype。"""
    if config.torch_dtype not in _MODEL_DTYPES:
        raise ValueError("不支持的模型 dtype: " + config.torch_dtype)
    return _MODEL_DTYPES[config.torch_dtype]


@dataclass(frozen=True)
class ModelConfig:
    """已解析的静态模型配置（不含权重张量，对齐 vLLM ModelConfig 语义）。

    model:        Hugging Face repo ID 或本地模型目录路径。
    arch_config:  从 config.json 解析的模型结构配置（Qwen3Config）。
    revision:     可选固定 revision（None 时由 MODEL_REVISIONS 自动解析）。
    dtype:        可选显式覆盖精度名称（float16 / bfloat16 / float32；None 沿用
                  arch_config.torch_dtype）。
    resolved_dir: 已解析的本地模型目录路径（经 from_pretrained 构造时自动填充）。
    """

    model: str
    arch_config: Qwen3Config
    revision: str | None = None
    dtype: str | None = None
    resolved_dir: str | None = None

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("ModelConfig.model 不能为空字符串")
        if self.revision is not None and not self.revision.strip():
            raise ValueError("ModelConfig.revision 不能为空字符串")
        if self.dtype is not None and self.dtype not in _MODEL_DTYPES:
            raise ValueError(
                f"不支持的模型 dtype: {self.dtype!r}，可选: {sorted(_MODEL_DTYPES)}"
            )
        if self.resolved_dir is not None and not self.resolved_dir.strip():
            raise ValueError("ModelConfig.resolved_dir 不能为空字符串")
        # 提前校验最终生效的 dtype（含 arch_config.torch_dtype）
        _ = self.torch_dtype

    @classmethod
    def from_pretrained(
        cls,
        model: str | Path,
        revision: str | None = None,
        dtype: str | None = None,
    ) -> "ModelConfig":
        """解析本地/远端模型目录并仅读取 config.json 构造静态 ModelConfig（不加载
        权重）。"""
        from mini_infra.model.loader import resolve_model_directory

        model_str = str(model)
        if not model_str.strip():
            raise ValueError("ModelConfig.model 不能为空字符串")
        if revision is not None and not revision.strip():
            raise ValueError("ModelConfig.revision 不能为空字符串")
        if dtype is not None and dtype not in _MODEL_DTYPES:
            raise ValueError(
                f"不支持的模型 dtype: {dtype!r}，可选: {sorted(_MODEL_DTYPES)}"
            )
        resolved_dir = resolve_model_directory(model_str, revision)
        arch_config = Qwen3Config.from_model_directory(resolved_dir)
        return cls(
            model=model_str,
            arch_config=arch_config,
            revision=revision,
            dtype=dtype,
            resolved_dir=resolved_dir,
        )

    @property
    def vocab_size(self) -> int:
        """模型词表大小（来自 arch_config.vocab_size）。"""
        return self.arch_config.vocab_size

    @property
    def torch_dtype(self) -> torch.dtype:
        """最终生效的 PyTorch 精度类型（显式 dtype 优先，否则沿用
        arch_config.torch_dtype）。"""
        return (
            _MODEL_DTYPES[self.dtype]
            if self.dtype is not None
            else model_dtype_from_config(self.arch_config)
        )
