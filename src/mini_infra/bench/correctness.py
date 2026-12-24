"""基准评测输出黄金门禁（Golden Output Correctness Gate）。"""

from __future__ import annotations

import json
from dataclasses import dataclass

import torch

from mini_infra.bench.env import git_info
from mini_infra.bench.paths import GOLDEN_OUTPUT_PATH
from mini_infra.engine import EngineConfig, Qwen3Tokenizer
from mini_infra.entrypoints import GenerationOptions, generate
from mini_infra.model import (
    ModelConfig,
    Qwen3Config,
    model_dtype_from_config,
    resolve_model_directory,
)
from mini_infra.verification.numerics import (
    are_tensors_finite,
    first_token_logit_errors,
    is_model_parity_passed,
    resolve_logits_atol,
)
from mini_infra.worker import WorkerResourcePool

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


def _resolve_model_dtype(
    model_config: ModelConfig,
    device: torch.device,
    resource_pool: WorkerResourcePool | None,
) -> torch.dtype:
    if model_config.torch_dtype is not None:
        return model_config.torch_dtype
    if resource_pool is not None:
        model = resource_pool.acquire_model(model_config, device)
        return next(model.parameters()).dtype
    model_dir = resolve_model_directory(model_config.model, model_config.revision)
    return model_dtype_from_config(Qwen3Config.from_model_directory(model_dir))


def check_correctness(
    model_config: ModelConfig,
    tokenizer: Qwen3Tokenizer,
    config: EngineConfig,
    device: torch.device,
    update_golden: bool = False,  # infra-legacy(naming): 对齐 CLI --update-golden 参数名
    *,
    resource_pool: WorkerResourcePool | None = None,
) -> CorrectnessReport:
    """正确性门禁：固定 prompt 的 greedy 输出必须与 golden 一致（低精度非 eager 后端按首步
    Logits 对齐）。"""
    if update_golden and config.attention_backend != "eager":
        raise ValueError("golden 基准只能由 eager attention backend 生成")
    ids = torch.tensor([tokenizer.encode_chat_prompt(GOLDEN_PROMPT)], device=device)
    # Golden 基准为单请求（batch=1）bfloat16 输出；单请求校验时将并发容量置空（按请求数推
    # 导为 1），
    # 避免 DenseSlotCache 因预分配空闲 batch slot 触发 cuBLAS GEMV -> Tensor Core GEMM 算
    # 子切换舍入翻转
    single_config = config.with_max_running_requests(None)
    options = (
        GenerationOptions(logits_capture="first-token")
        if not update_golden and config.attention_backend != "eager"
        else None
    )
    res = generate(
        single_config,
        model_config,
        device,
        ids,
        GOLDEN_MAX_OUTPUT_TOKENS,
        options=options,
        resource_pool=resource_pool,
    )
    tokens = res.padded_output_tokens(0).tolist()

    if update_golden:
        GOLDEN_OUTPUT_PATH.write_text(
            json.dumps(
                {
                    "prompt": GOLDEN_PROMPT,
                    "tokens": tokens,
                    "commit": git_info()["commit"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[golden] 已写入 {GOLDEN_OUTPUT_PATH.name}（{len(tokens)} tokens）")
        return CorrectnessReport(
            checked=True, passed=True, match_ratio=1.0, updated_golden=True
        )

    if not GOLDEN_OUTPUT_PATH.exists():
        print("[golden] 未找到 golden 文件，跳过正确性检查（先用 --update-golden 生成）")
        return CorrectnessReport(
            checked=False, passed=None, match_ratio=None, updated_golden=False
        )

    golden = json.loads(GOLDEN_OUTPUT_PATH.read_text(encoding="utf-8"))["tokens"]
    n = min(len(golden), len(tokens))
    matched = sum(a == b for a, b in zip(golden[:n], tokens[:n]))
    ratio = matched / n if n else 0.0
    is_passed = tokens == golden
    model_dtype = _resolve_model_dtype(model_config, device, resource_pool)
    if (
        not is_passed
        and config.attention_backend != "eager"
        and model_dtype != torch.float32
    ):
        eager_res = generate(
            single_config.with_attention_backend("eager"),
            model_config,
            device,
            ids,
            1,
            options=GenerationOptions(logits_capture="first-token"),
            resource_pool=resource_pool,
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
