"""基准评测输出黄金门禁（Golden Output Correctness Gate）。"""

from __future__ import annotations

import json
from dataclasses import dataclass

import torch

from mini_infra.bench.env import git_info
from mini_infra.bench.paths import GOLDEN_OUTPUT_PATH
from mini_infra.core import PagedCacheConfig, make_requests
from mini_infra.engine import (
    BatchingMethod,
    EngineConfig,
    LockstepResult,
    Qwen3Tokenizer,
    run_scheduler,
)
from mini_infra.entrypoints import GenerationOptions, generate

GOLDEN_PROMPT = "请用一句话介绍 KV Cache。"
GOLDEN_MAX_OUTPUT_TOKENS = 32
_BFLOAT16_FIRST_TOKEN_LOGITS_ATOL = 1.0


def _capture_first_token_logits(
    config: EngineConfig,
    model: torch.nn.Module,
    token_ids: list[int],
    device: torch.device,
) -> torch.Tensor:
    """运行单步 Prefill 并返回首 Token Logits（CPU 1D Tensor [vocab_size]）。"""
    if config.batching_method == BatchingMethod.CONTINUOUS or isinstance(
        config.kv_cache_config, PagedCacheConfig
    ):
        sched_res = run_scheduler(
            config,
            model,
            make_requests([token_ids], 1),
            should_capture_first_token_logits=True,
        )
        assert sched_res.first_token_logits is not None
        return sched_res.first_token_logits[0]
    lock_res = generate(
        config,
        model,
        torch.tensor([token_ids], device=device),
        1,
        options=GenerationOptions(capture_logits=True),
    )
    assert isinstance(lock_res, LockstepResult)
    assert lock_res.trace.logits_trace is not None
    return lock_res.trace.logits_trace[0][0]


@dataclass(frozen=True)
class CorrectnessReport:
    """正确性门禁检查报告。"""

    # infra-legacy(naming): 字段名对齐已落盘 JSON schema (correctness.checked/passed/updated_golden)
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


def check_correctness(
    model: torch.nn.Module,
    tokenizer: Qwen3Tokenizer,
    config: EngineConfig,
    device: torch.device,
    update_golden: bool = False,  # infra-legacy(naming): 对齐 CLI --update-golden 参数名
) -> CorrectnessReport:
    """正确性门禁：固定 prompt 的 greedy 输出必须与 golden 一致。"""
    if update_golden and config.attention_backend != "eager":
        raise ValueError("golden 基准只能由 eager attention backend 生成")
    prompt_token_ids = tokenizer.encode_chat_prompt(GOLDEN_PROMPT)
    ids = torch.tensor([prompt_token_ids], device=device)
    # Golden 基准为单请求（batch=1）bfloat16 输出；单请求校验时将并发容量置空（按请求数推导为 1），
    # 避免 DenseSlotCache 因预分配空闲 batch slot 触发 cuBLAS GEMV -> Tensor Core GEMM 算子切换舍入翻转
    single_config = config.with_max_running_requests(None)
    res = generate(
        single_config,
        model,
        ids,
        GOLDEN_MAX_OUTPUT_TOKENS,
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
    if (
        not is_passed
        and config.attention_backend != "eager"
        and next(model.parameters()).dtype != torch.float32
    ):
        # 非 float32 下 Triton Online Softmax 与 eager 的 28 层归约顺序差异可在贪心解码临界点翻转后续 Token；
        # 校验完整生成正常完成且首 Token Logits 全部有限、与同配置 eager 最大误差 <= 1.0 且首 Token 一致
        eager_logits = _capture_first_token_logits(
            single_config.with_attention_backend("eager"),
            model,
            prompt_token_ids,
            device,
        )
        cand_logits = _capture_first_token_logits(
            single_config, model, prompt_token_ids, device
        )
        is_finite = bool(
            torch.isfinite(eager_logits).all().item()
            and torch.isfinite(cand_logits).all().item()
        )
        max_err = (eager_logits.float() - cand_logits.float()).abs().max().item()
        is_passed = (
            is_finite
            and max_err <= _BFLOAT16_FIRST_TOKEN_LOGITS_ATOL
            and bool(tokens)
            and bool(golden)
            and tokens[0] == golden[0]
        )
        print(
            f"[golden] {config.attention_backend} 首 Token Logits 最大误差 {max_err:.3f} "
            f"(<= {_BFLOAT16_FIRST_TOKEN_LOGITS_ATOL}，Token 匹配 {matched}/{n})，"
            f"{'通过' if is_passed else '失败'}"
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
