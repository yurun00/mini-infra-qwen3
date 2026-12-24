"""评测执行上下文（BenchmarkExecutionContext）：持有单次或批量评测共享的模型与环境信息。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any

import torch

from mini_infra.bench.correctness import CorrectnessReport
from mini_infra.bench.efficiency import HardwarePeakSpecs, ModelCostProfile
from mini_infra.bench.env import git_info, gpu_info, require_cuda
from mini_infra.engine import EngineConfig, Qwen3Tokenizer
from mini_infra.model import ModelConfig, resolve_model_directory
from mini_infra.worker import WorkerResourcePool


@dataclass
class BenchmarkExecutionContext:
    """一次评测运行（单个 suite、单个 case 或 sweep 内多个 suite）共享的模型配置、环境信息
    与 Worker 资源池。"""

    model_config: ModelConfig
    tokenizer: Qwen3Tokenizer | None
    device: torch.device
    vocab: int
    dtype: torch.dtype
    env: dict[str, Any]
    peaks: HardwarePeakSpecs
    cost: ModelCostProfile | None
    git: dict[str, Any]
    correctness_cache: dict[EngineConfig, CorrectnessReport] = field(default_factory=dict)
    resource_pool: WorkerResourcePool | None = None

    @property
    def commit(self) -> str:
        return str(self.git.get("commit", "unknown"))

    @property
    def dirty(self) -> bool:
        return bool(self.git.get("dirty", False))

    def close(self) -> None:
        """确定性释放 WorkerResourcePool 持有的模型与 CUDA graph pool 句柄（幂等）。"""
        if self.resource_pool is not None:
            self.resource_pool.close()

    def __enter__(self) -> BenchmarkExecutionContext:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> BenchmarkExecutionContext:
        """要求 CUDA、经 WorkerResourcePool 加载模型并采集环境信息，构建
        BenchmarkExecutionContext。"""
        device = require_cuda()
        model_config = ModelConfig(args.model, revision=args.revision)
        model_dir = resolve_model_directory(args.model, args.revision)
        tokenizer = Qwen3Tokenizer(model_dir)
        resource_pool = WorkerResourcePool()
        try:
            model = resource_pool.acquire_model(model_config, device)
        except BaseException:
            resource_pool.close()
            raise
        env = gpu_info(device)
        peaks = HardwarePeakSpecs.lookup(
            env["gpu"], args.peak_bandwidth_gbs, args.peak_tflops
        )
        if peaks.bandwidth_gbs is None or peaks.tflops is None:
            print(
                f"[warn] 未识别 GPU 峰值规格 {env['gpu']}，对应 MBU/MFU 将为空（可用 --peak-* 指定）"
            )
        return cls(
            model_config=model_config,
            tokenizer=tokenizer,
            device=device,
            vocab=model.config.vocab_size,
            dtype=next(model.parameters()).dtype,
            env=env,
            peaks=peaks,
            cost=ModelCostProfile.from_model(model),
            git=git_info(),
            resource_pool=resource_pool,
        )


__all__ = [
    "BenchmarkExecutionContext",
]
