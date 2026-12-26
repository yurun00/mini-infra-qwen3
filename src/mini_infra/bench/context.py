"""评测执行上下文（BenchmarkExecutionContext）：持有单次或批量评测共享的模型与环境信息。"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

from mini_infra.bench.correctness import CorrectnessReport
from mini_infra.bench.efficiency import HardwarePeakSpecs, ModelCostProfile
from mini_infra.bench.env import git_info, gpu_info, require_cuda
from mini_infra.config import EngineConfig
from mini_infra.engine import Qwen3Tokenizer
from mini_infra.model import ModelConfig
from mini_infra.worker import WorkerResourcePool, open_resource_pool


@dataclass
class BenchmarkExecutionContext:
    """一次评测运行（单个 suite、单个 case 或 sweep 内多个 suite）共享的模型配置、环境信息
    与 Worker 资源池。"""

    model_config: ModelConfig
    tokenizer: Qwen3Tokenizer | None
    device: torch.device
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

    @classmethod
    @contextmanager
    def from_args(cls, args: argparse.Namespace) -> Iterator[BenchmarkExecutionContext]:
        """要求 CUDA、打开共享 WorkerResourcePool 加载模型并采集环境信息，退出上下文时先
        还原作用域再释放池内资源。"""
        device = require_cuda()
        model_config = ModelConfig.from_pretrained(
            args.model,
            revision=args.revision,
            dtype=args.dtype,
        )
        assert model_config.resolved_dir is not None
        tokenizer = Qwen3Tokenizer(model_config.resolved_dir)
        with open_resource_pool() as resource_pool:
            model = resource_pool.acquire_model(model_config, device)
            env = gpu_info(device)
            peaks = HardwarePeakSpecs.lookup(
                env["gpu"], args.peak_bandwidth_gbs, args.peak_tflops
            )
            if peaks.bandwidth_gbs is None or peaks.tflops is None:
                print(
                    f"[warn] 未识别 GPU 峰值规格 {env['gpu']}，对应 MBU/MFU 将为空（可用 --peak-* 指定）"
                )
            yield cls(
                model_config=model_config,
                tokenizer=tokenizer,
                device=device,
                env=env,
                peaks=peaks,
                cost=ModelCostProfile.from_model(model),
                git=git_info(),
                resource_pool=resource_pool,
            )


__all__ = [
    "BenchmarkExecutionContext",
]
