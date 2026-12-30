"""无副作用的 Logits 数值比对与精度感知等价判据原语（供 verification 与 bench.correctness
共用）。"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from mini_infra.engine import GenerationResult, ScheduleResult

FLOAT32_LOGITS_ATOL = 1e-4
LOW_PRECISION_FIRST_TOKEN_LOGITS_ATOL = 1.0


def resolve_logits_atol(
    dtype: torch.dtype | str,
    logits_atol: float | None = None,
) -> float:
    """解析 Logits 最大绝对误差容差：显式指定优先，否则 float32 取 1e-4、低精度首步取
    1.0。"""
    if logits_atol is not None:
        if logits_atol < 0:
            raise ValueError("logits_atol 不能为负数")
        return logits_atol
    is_fp32 = dtype is torch.float32 or dtype == "float32"
    return FLOAT32_LOGITS_ATOL if is_fp32 else LOW_PRECISION_FIRST_TOKEN_LOGITS_ATOL


def are_tensors_finite(tensors: Sequence[torch.Tensor]) -> bool:
    """判断一组张量是否全部元素有限（无 NaN / Inf）。"""
    return all(bool(torch.isfinite(tensor).all().item()) for tensor in tensors)


def logits_abs_error(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
) -> tuple[float, float]:
    """计算两组 Logits 的 (最大绝对误差, 平均绝对误差)，先转 float32 再相减避免低精度截
    断。"""
    difference = (reference_logits.float() - candidate_logits.float()).abs()
    return difference.max().item(), difference.mean().item()


def first_token_logit_errors(
    reference: GenerationResult,
    candidate: GenerationResult,
) -> dict[str, float]:
    """逐请求计算两次生成运行首 Token Logits 的最大绝对误差（须开启首步或全步 Logits 采
    集）。"""
    if reference.first_token_logits is None or candidate.first_token_logits is None:
        raise ValueError("first_token_logit_errors 要求两侧均已采集 first_token_logits")
    return {
        str(seq.request_idx): logits_abs_error(ref_logits, cand_logits)[0]
        for seq, ref_logits, cand_logits in zip(
            reference.sequences,
            reference.first_token_logits,
            candidate.first_token_logits,
        )
    }


def all_step_logit_errors(
    reference: ScheduleResult,
    candidate: ScheduleResult,
) -> dict[str, float]:
    """逐请求计算两次调度运行全步 Logits 的最大绝对误差（须开启 all-steps 采集）。"""
    if reference.all_step_logits is None or candidate.all_step_logits is None:
        raise ValueError("all_step_logit_errors 要求两侧均已采集 all_step_logits")
    errors: dict[str, float] = {}
    for seq, ref_logits, cand_logits in zip(
        reference.sequences,
        reference.all_step_logits,
        candidate.all_step_logits,
    ):
        common_steps = min(ref_logits.shape[0], cand_logits.shape[0])
        errors[str(seq.request_idx)] = (
            logits_abs_error(ref_logits[:common_steps], cand_logits[:common_steps])[0]
            if common_steps > 0
            else 0.0
        )
    return errors


def is_model_parity_passed(
    *,
    dtype: torch.dtype | str,
    is_tokens_matched: bool,
    max_first_token_logit_error: float,
    max_all_steps_logit_error: float | None = None,
    is_logits_finite: bool = True,
    logits_atol: float | None = None,
) -> bool:
    """按模型精度判定生成结果是否满足数值等价门禁。

    - float32：要求 Logits 全部有限、Greedy Token 100% 一致，且全步（未提供则取首步）最大
      误差 <= atol；
    - 低精度（bfloat16 / float16）：因多层归约顺序差异可在贪心临界点翻转后续 Token，
      要求捕获 Logits 全部有限且同输入的首 Token Logits 最大误差 <= atol。
    """
    resolved_atol = resolve_logits_atol(dtype, logits_atol)
    if not is_logits_finite:
        return False
    is_fp32 = dtype is torch.float32 or dtype == "float32"
    if is_fp32:
        effective_error = (
            max_first_token_logit_error
            if max_all_steps_logit_error is None
            else max_all_steps_logit_error
        )
        return is_tokens_matched and effective_error <= resolved_atol
    return max_first_token_logit_error <= resolved_atol


__all__ = [
    "FLOAT32_LOGITS_ATOL",
    "LOW_PRECISION_FIRST_TOKEN_LOGITS_ATOL",
    "all_step_logit_errors",
    "are_tensors_finite",
    "first_token_logit_errors",
    "is_model_parity_passed",
    "logits_abs_error",
    "resolve_logits_atol",
]
