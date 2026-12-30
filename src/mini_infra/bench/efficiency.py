"""硬件峰值规格、模型理论工作量画像与算力/显存带宽利用率（MFU/MBU）计算。"""

from __future__ import annotations

import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mini_infra.core.scheduler import SchedulePhase

if TYPE_CHECKING:
    from mini_infra.engine.results import ScheduleResult

GPU_PEAK_SPECS = {
    "L4": (300.0, 121.0),
    "T4": (320.0, 65.0),
    "A10": (600.0, 125.0),
    "A100": (1555.0, 312.0),
    "H100": (3350.0, 989.0),
    "L40S": (864.0, 362.0),
    "4090": (1008.0, 165.0),
    "3090": (936.0, 71.0),
}


@dataclass(frozen=True)
class HardwarePeakSpecs:
    """GPU 峰值显存带宽 (GB/s) 与 FP16 峰值算力 (TFLOPS)。"""

    bandwidth_gbs: float | None
    tflops: float | None

    def to_dict(self) -> dict[str, float | None]:
        return {"bandwidth_gbs": self.bandwidth_gbs, "tflops": self.tflops}

    @staticmethod
    def _match_name(gpu_name: str) -> tuple[float | None, float | None]:
        """按词边界匹配 GPU 型号，优先最长 key：避免 `A10` 命中 `A100`、`L4` 命中
        `L40S`。"""
        best_key: str | None = None
        for key in GPU_PEAK_SPECS:
            if re.search(rf"(?<![0-9A-Za-z]){re.escape(key)}(?![0-9])", gpu_name) and (
                best_key is None or len(key) > len(best_key)
            ):
                best_key = key
        return GPU_PEAK_SPECS[best_key] if best_key is not None else (None, None)

    @classmethod
    def lookup(
        cls,
        gpu_name: str,
        bandwidth_gbs: float | None = None,
        tflops: float | None = None,
    ) -> HardwarePeakSpecs:
        """推断或覆盖 GPU 峰值显存带宽 (GB/s) 与 FP16 峰值算力 (TFLOPS)。"""
        spec = cls._match_name(gpu_name)
        return cls(bandwidth_gbs=bandwidth_gbs or spec[0], tflops=tflops or spec[1])


@dataclass(frozen=True)
class ModelCostProfile:
    """理想工作量模型（与引擎实现无关）：用于计算 MBU/MFU。"""

    n_params: int
    weight_bytes: int
    kv_bytes_per_token: int
    attn_flop_coeff: int

    def to_dict(self) -> dict[str, int]:
        return {
            "n_params": self.n_params,
            "weight_bytes": self.weight_bytes,
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "attn_flop_coeff": self.attn_flop_coeff,
        }

    @classmethod
    def from_model(cls, model: torch.nn.Module) -> ModelCostProfile:
        """理想工作量模型（与引擎实现无关）：用于计算 MBU/MFU。

        weight_bytes：每个 decode step 至少读取一遍全部权重（tied embedding 只算一份，
        lm_head 会读它）。
        flops_per_token：2 * 参数量（线性层）；注意力部分另按上下文长度计算。
        """
        cfg = model.config
        params = list(model.parameters())
        elem = params[0].element_size()
        n_params = sum(p.numel() for p in params)
        return cls(
            n_params=n_params,
            weight_bytes=n_params * elem,
            kv_bytes_per_token=2
            * cfg.num_hidden_layers
            * cfg.num_key_value_heads
            * cfg.head_dim
            * elem,
            attn_flop_coeff=cfg.num_hidden_layers
            * cfg.num_attention_heads
            * cfg.head_dim,
        )


@dataclass(frozen=True)
class EfficiencyMetrics:
    """基于理想工作量与实测延迟计算的 prefill/decode 算力 (MFU) 与带宽利用率 (MBU)。"""

    prefill_mfu: float | None = None
    decode_mfu: float | None = None
    decode_mbu: float | None = None

    def to_dict(self) -> dict[str, float | None]:
        return {
            "prefill_mfu": self.prefill_mfu,
            "decode_mfu": self.decode_mfu,
            "decode_mbu": self.decode_mbu,
        }

    @classmethod
    def compute(
        cls,
        cost: ModelCostProfile,
        peaks: HardwarePeakSpecs,
        batch: int,
        prompt_len: int | Sequence[int],
        max_new_tokens: int | Sequence[int],
        ttft_ms: float,
        tpot_ms: float,
    ) -> EfficiencyMetrics:
        """基于理想工作量与实测延迟，计算 prefill/decode 的 MFU 与 decode 的 MBU（带宽利用
        率）。"""
        avg_out_len = (
            sum(max_new_tokens) / len(max_new_tokens)
            if isinstance(max_new_tokens, Sequence)
            and not isinstance(max_new_tokens, str)
            else max_new_tokens
        )

        n_params = cost.n_params
        attn_flop_coeff = cost.attn_flop_coeff
        weight_bytes = cost.weight_bytes
        kv_bytes_per_token = cost.kv_bytes_per_token

        tflops = peaks.tflops
        bandwidth_gbs = peaks.bandwidth_gbs

        if isinstance(prompt_len, Sequence) and not isinstance(prompt_len, str):
            avg_prompt_len = sum(prompt_len) / len(prompt_len)
            ctx = avg_prompt_len + avg_out_len / 2
            sum_prefill_flops = sum(
                2 * n_params * pl + 2 * attn_flop_coeff * pl**2 for pl in prompt_len
            )
        else:
            ctx = prompt_len + avg_out_len / 2
            sum_prefill_flops = batch * (
                2 * n_params * prompt_len + 2 * attn_flop_coeff * prompt_len**2
            )

        prefill_mfu = None
        decode_mfu = None
        decode_mbu = None

        if tflops:
            peak_flops = tflops * 1e12
            prefill_mfu = (
                sum_prefill_flops / (ttft_ms / 1000) / peak_flops if ttft_ms else None
            )
            dec = batch * (2 * n_params + 4 * attn_flop_coeff * ctx)
            decode_mfu = dec / (tpot_ms / 1000) / peak_flops if tpot_ms else None
        if bandwidth_gbs and tpot_ms:
            moved = weight_bytes + batch * ctx * kv_bytes_per_token
            decode_mbu = moved / (tpot_ms / 1000) / (bandwidth_gbs * 1e9)
        return cls(
            prefill_mfu=prefill_mfu,
            decode_mfu=decode_mfu,
            decode_mbu=decode_mbu,
        )

    @classmethod
    def compute_for_schedule(
        cls,
        cost: ModelCostProfile,
        peaks: HardwarePeakSpecs,
        runs: Sequence[ScheduleResult],
    ) -> EfficiencyMetrics:
        """基于多轮 ScheduleResult 估算 Scheduler 侧 Target 模型的 Prefill MFU 与 Decode
        MFU/MBU（多轮取中位数）。

        - Prefill MFU：按扣除 prefix cache 命中后的有效 Prompt FLOPs 与 Prefill / MIXED
          归因 Target 模型时间计算；
        - Decode MBU / MFU：按纯 SchedulePhase.DECODE 步的 Target 纯模型耗时
          （model_ms - draft_model_ms）与权重 + KV 访存量计算，避免 Speculative Draft
          耗时混淆 Target 侧效率口径。
        """
        prefill_mfus: list[float] = []
        decode_mfus: list[float] = []
        decode_mbus: list[float] = []

        peak_flops = (
            peaks.tflops * 1e12
            if peaks.tflops is not None and peaks.tflops > 0.0
            else None
        )
        peak_bandwidth = (
            peaks.bandwidth_gbs * 1e9
            if peaks.bandwidth_gbs is not None and peaks.bandwidth_gbs > 0.0
            else None
        )

        for run in runs:
            if peak_flops is not None:
                sum_prefill_flops = 0
                for seq in run.sequences:
                    hit_tokens = (
                        seq.initial_prefix_cache_hit_tokens
                        + seq.initial_external_cache_hit_tokens
                    )
                    sum_prefill_flops += 2 * cost.n_params * (
                        seq.prompt_len - hit_tokens
                    ) + 2 * cost.attn_flop_coeff * (seq.prompt_len**2 - hit_tokens**2)
                prefill_target_ms = 0.0
                for event in run.events:
                    target_ms = event.model_ms - event.draft_model_ms
                    if event.phase is SchedulePhase.PREFILL:
                        prefill_target_ms += target_ms
                    elif event.phase is SchedulePhase.MIXED:
                        prefill_target_ms += target_ms * (
                            event.num_prefill_tokens / event.num_scheduled_tokens
                        )
                if prefill_target_ms > 0.0:
                    prefill_mfus.append(
                        sum_prefill_flops / (prefill_target_ms / 1000.0) / peak_flops
                    )

            decode_events = [
                event for event in run.events if event.phase is SchedulePhase.DECODE
            ]
            decode_target_ms = sum(
                event.model_ms - event.draft_model_ms for event in decode_events
            )
            if decode_target_ms > 0.0:
                decode_target_s = decode_target_ms / 1000.0
                if peak_bandwidth is not None:
                    moved_bytes = (
                        len(decode_events) * cost.weight_bytes
                        + sum(event.accessed_kv_cache_tokens for event in decode_events)
                        * cost.kv_bytes_per_token
                    )
                    decode_mbus.append(moved_bytes / decode_target_s / peak_bandwidth)
                if peak_flops is not None:
                    decode_flops = sum(
                        2 * cost.n_params * event.num_scheduled_tokens
                        + 4
                        * cost.attn_flop_coeff
                        * event.accessed_kv_cache_tokens
                        * (event.num_scheduled_tokens / event.num_scheduled_requests)
                        for event in decode_events
                    )
                    decode_mfus.append(decode_flops / decode_target_s / peak_flops)

        return cls(
            prefill_mfu=statistics.median(prefill_mfus) if prefill_mfus else None,
            decode_mfu=statistics.median(decode_mfus) if decode_mfus else None,
            decode_mbu=statistics.median(decode_mbus) if decode_mbus else None,
        )


__all__ = [
    "EfficiencyMetrics",
    "GPU_PEAK_SPECS",
    "HardwarePeakSpecs",
    "ModelCostProfile",
]
