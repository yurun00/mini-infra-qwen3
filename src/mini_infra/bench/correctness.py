"""基准评测输出黄金门禁（Golden Output Correctness Gate）。"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

import torch

from mini_infra.bench.env import git_info
from mini_infra.bench.paths import GOLDEN_OUTPUT_PATH
from mini_infra.config import EngineConfig
from mini_infra.engine import Qwen3Tokenizer
from mini_infra.entrypoints import GenerationOptions, generate
from mini_infra.model import ModelConfig
from mini_infra.verification.numerics import (
    are_tensors_finite,
    first_token_logit_errors,
    is_model_parity_passed,
    resolve_logits_atol,
)

GOLDEN_PROMPT = "请用一句话介绍 KV Cache。"
GOLDEN_MAX_OUTPUT_TOKENS = 32


@dataclass(frozen=True)
class CorrectnessReport:
    """正确性门禁检查报告。"""

    # infra-legacy(naming): 字段名对齐已落盘 JSON schema
    # (correctness.checked/passed/updated_golden)
    checked: bool
    passed: bool | None
    match_ratio: float | None
    updated_golden: bool = False

    def to_dict(self) -> dict[str, bool | float | None]:
        return {
            "checked": self.checked,
            "passed": self.passed,
            "match_ratio": self.match_ratio,
            "updated_golden": self.updated_golden,
        }


def _check_speculative_self_parity(
    model_config: ModelConfig,
    single_config: EngineConfig,
    device: torch.device,
    prompt_ids: list[int],
) -> CorrectnessReport:
    """Speculative Decoding 正确性门禁：与同配置 Target-only 基线执行自对齐校验。"""
    model_dtype = model_config.torch_dtype
    options = (
        GenerationOptions(logits_capture="first-token")
        if model_dtype != torch.float32
        else None
    )
    spec_res = generate(
        single_config,
        model_config,
        device,
        prompt_ids,
        GOLDEN_MAX_OUTPUT_TOKENS,
        options=options,
    )
    target_res = generate(
        replace(single_config, speculative_config=None),
        model_config,
        device,
        prompt_ids,
        GOLDEN_MAX_OUTPUT_TOKENS,
        options=options,
    )
    spec_tokens = spec_res.padded_output_tokens(0).tolist()
    target_tokens = target_res.padded_output_tokens(0).tolist()
    num_compared = min(len(target_tokens), len(spec_tokens))
    matched = sum(
        a == b for a, b in zip(target_tokens[:num_compared], spec_tokens[:num_compared])
    )
    ratio = matched / num_compared if num_compared else 0.0
    is_passed = spec_tokens == target_tokens
    if not is_passed and model_dtype != torch.float32:
        assert target_res.first_token_logits is not None
        assert spec_res.first_token_logits is not None
        max_err = max(first_token_logit_errors(target_res, spec_res).values())
        atol = resolve_logits_atol(model_dtype)
        is_passed = (
            is_model_parity_passed(
                dtype=model_dtype,
                is_tokens_matched=False,
                max_first_token_logit_error=max_err,
                is_logits_finite=are_tensors_finite(
                    (*target_res.first_token_logits, *spec_res.first_token_logits)
                ),
                logits_atol=atol,
            )
            and bool(spec_tokens)
            and bool(target_tokens)
            and spec_tokens[0] == target_tokens[0]
        )
        print(
            f"[spec-parity] 首 Token Logits 最大误差 {max_err:.3f} "
            f"(<= {atol}，Token 匹配 {matched}/{num_compared})，"
            f"{'通过' if is_passed else '失败'}"
        )
    else:
        print(
            f"[spec-parity] 匹配 {matched}/{num_compared}，"
            f"{'通过' if is_passed else '失败'}"
        )
    return CorrectnessReport(
        checked=True, passed=is_passed, match_ratio=ratio, updated_golden=False
    )


def _dtype_key(dtype: torch.dtype) -> str:
    """将 PyTorch dtype 转为 golden 索引键（如 'bfloat16' / 'float16' / 'float32'）。"""
    return str(dtype).removeprefix("torch.")


def _load_golden_entries() -> dict[str, dict[str, dict[str, object]]]:
    """读取多模型多精度 golden 索引表 `entries[model][dtype]`；文件不存在返回空表。"""
    if not GOLDEN_OUTPUT_PATH.exists():
        return {}
    raw = json.loads(GOLDEN_OUTPUT_PATH.read_text(encoding="utf-8"))
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        raise ValueError(
            f"{GOLDEN_OUTPUT_PATH.name} 缺少合法的 entries 索引表（期望按 model -> dtype 组织）"
        )
    return entries


def _write_golden_entry(
    model_name: str,
    dtype_key: str,
    tokens: list[int],
    commit: str,
) -> None:
    """写入或更新单个 `(model, dtype)` 的 golden 输出条目，保留其余已有条目。"""
    entries = _load_golden_entries()
    model_entries = dict(entries.get(model_name, {}))
    model_entries[dtype_key] = {"tokens": tokens, "commit": commit}
    entries[model_name] = dict(sorted(model_entries.items()))
    payload = {
        "prompt": GOLDEN_PROMPT,
        "max_output_tokens": GOLDEN_MAX_OUTPUT_TOKENS,
        "entries": dict(sorted(entries.items())),
    }
    GOLDEN_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_OUTPUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def check_correctness(
    model_config: ModelConfig,
    tokenizer: Qwen3Tokenizer,
    config: EngineConfig,
    device: torch.device,
    update_golden: bool = False,  # infra-legacy(naming): 对齐 CLI --update-golden 参数名
) -> CorrectnessReport:
    """正确性门禁：按 `(model, dtype)` 查表比对 golden；Speculative 路径与同配置
    Target-only 自对齐。"""
    model_dtype = model_config.torch_dtype
    model_key = model_config.model
    dtype_key = _dtype_key(model_dtype)
    if update_golden:
        if config.attention_backend != "eager":
            raise ValueError("golden 基准只能由 eager attention backend 生成")
        if config.speculative_config is not None:
            raise ValueError("golden 基准不能由 speculative decoding 生成")
        if config.kv_offloading_config is not None:
            raise ValueError("golden 基准不能由 kv offloading 生成")

    # Golden 基准为单请求（batch=1）输出；单请求校验时将并发容量置空（按请求数推导为 1），
    # 避免 DenseSlotCache 因预分配空闲 batch slot 触发 cuBLAS GEMV -> Tensor Core GEMM 算
    # 子切换舍入翻转
    single_config = replace(
        config,
        scheduler_config=replace(config.scheduler_config, max_running_requests=None),
    )
    if config.speculative_config is not None:
        prompt_ids = tokenizer.encode_chat_prompt(GOLDEN_PROMPT)
        return _check_speculative_self_parity(
            model_config, single_config, device, prompt_ids
        )

    golden: list[int] | None = None
    if not update_golden:
        if not GOLDEN_OUTPUT_PATH.exists():
            print(
                "[golden] 未找到 golden 文件，跳过正确性检查（先用 --update-golden 生成）"
            )
            return CorrectnessReport(
                checked=False, passed=None, match_ratio=None, updated_golden=False
            )
        entries = _load_golden_entries()
        entry = entries.get(model_key, {}).get(dtype_key)
        if entry is None:
            print(
                f"[golden] 未找到 ({model_key}, {dtype_key}) 的 golden 基准，"
                "跳过正确性检查（可用 --update-golden 生成）"
            )
            return CorrectnessReport(
                checked=False, passed=None, match_ratio=None, updated_golden=False
            )
        golden = list(entry["tokens"])  # type: ignore[arg-type]

    prompt_ids = tokenizer.encode_chat_prompt(GOLDEN_PROMPT)
    options = (
        GenerationOptions(logits_capture="first-token")
        if not update_golden and config.attention_backend != "eager"
        else None
    )
    res = generate(
        single_config,
        model_config,
        device,
        prompt_ids,
        GOLDEN_MAX_OUTPUT_TOKENS,
        options=options,
    )
    tokens = res.padded_output_tokens(0).tolist()

    if update_golden:
        _write_golden_entry(model_key, dtype_key, tokens, str(git_info()["commit"]))
        print(
            f"[golden] 已写入 {GOLDEN_OUTPUT_PATH.name} "
            f"[({model_key}, {dtype_key}), {len(tokens)} tokens]"
        )
        return CorrectnessReport(
            checked=True, passed=True, match_ratio=1.0, updated_golden=True
        )

    assert golden is not None
    n = min(len(golden), len(tokens))
    matched = sum(a == b for a, b in zip(golden[:n], tokens[:n]))
    ratio = matched / n if n else 0.0
    is_passed = tokens == golden
    if (
        not is_passed
        and config.attention_backend != "eager"
        and model_dtype != torch.float32
    ):
        eager_res = generate(
            replace(single_config, attention_backend="eager"),
            model_config,
            device,
            prompt_ids,
            1,
            options=GenerationOptions(logits_capture="first-token"),
        )
        assert eager_res.first_token_logits is not None
        assert res.first_token_logits is not None
        max_err = max(first_token_logit_errors(eager_res, res).values())
        atol = resolve_logits_atol(model_dtype)
        is_passed = (
            is_model_parity_passed(
                dtype=model_dtype,
                is_tokens_matched=False,
                max_first_token_logit_error=max_err,
                is_logits_finite=are_tensors_finite(
                    (*eager_res.first_token_logits, *res.first_token_logits)
                ),
                logits_atol=atol,
            )
            and bool(tokens)
            and bool(golden)
            and tokens[0] == golden[0]
        )
        print(
            f"[golden] {config.attention_backend} 首 Token Logits 最大误差 {max_err:.3f} "
            f"(<= {atol}，Token 匹配 {matched}/{n})，{'通过' if is_passed else '失败'}"
        )
    else:
        print(f"[golden] 匹配 {matched}/{n}，{'通过' if is_passed else '失败'}")
    return CorrectnessReport(
        checked=True, passed=is_passed, match_ratio=ratio, updated_golden=False
    )


__all__ = [
    "CorrectnessReport",
    "GOLDEN_MAX_OUTPUT_TOKENS",
    "GOLDEN_PROMPT",
    "check_correctness",
]
