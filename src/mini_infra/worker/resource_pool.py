"""跨常驻 EngineCore 复用的 Worker 侧不可变/无状态资源池（归属 ④ worker data plane）。

核心职责与边界：
- 在同一进程 / 设备内为多个并存常驻 EngineCore 零拷贝共享只读模型权重与单一 CUDA
  graph pool 句柄；
- 每个 EngineCore / PagedRunner 独占自己的 physical block pool（PagedBlockCache），
  不在实例间共享可变 KV 显存，天然保证 prefix cache 与显存测量严格隔离。
"""

from __future__ import annotations

from types import TracebackType

import torch

from mini_infra.device import resolve_device
from mini_infra.model.config import ModelConfig, Qwen3Config, model_dtype_from_config
from mini_infra.model.loader import load_model, resolve_model_directory


class WorkerResourcePool:
    """Worker 侧只读权重与 CUDA graph pool 共享池。"""

    def __init__(self) -> None:
        self._resolved_dirs: dict[tuple[str, str | None], str] = {}
        self._models: dict[tuple[str, torch.device, torch.dtype], torch.nn.Module] = {}
        self._graph_pools: dict[torch.device, tuple[int, int]] = {}

    def acquire_model(
        self,
        model_config: ModelConfig,
        device: torch.device | str,
    ) -> torch.nn.Module:
        """按 (resolved_dir, device, effective_dtype) 加载或零拷贝复用只读模型权重。"""
        dir_key = (model_config.model, model_config.revision)
        if dir_key not in self._resolved_dirs:
            self._resolved_dirs[dir_key] = resolve_model_directory(
                model_config.model, model_config.revision
            )
        resolved_dir = self._resolved_dirs[dir_key]
        resolved_device = resolve_device(device)
        resolved_dtype = (
            model_config.torch_dtype
            if model_config.torch_dtype is not None
            else model_dtype_from_config(Qwen3Config.from_model_directory(resolved_dir))
        )
        key = (resolved_dir, resolved_device, resolved_dtype)
        if key not in self._models:
            self._models[key] = load_model(
                resolved_dir, resolved_device, dtype=resolved_dtype
            )
        return self._models[key]

    def get_graph_pool(self, device: torch.device | str) -> tuple[int, int]:
        """返回指定设备共享的 CUDA graph pool 句柄（每设备创建一次）。"""
        resolved_device = resolve_device(device)
        if resolved_device not in self._graph_pools:
            self._graph_pools[resolved_device] = torch.cuda.graph_pool_handle()
        return self._graph_pools[resolved_device]

    def close(self) -> None:
        """清空池内持有的全部模型与 graph pool 句柄引用（幂等）。"""
        self._resolved_dirs.clear()
        self._models.clear()
        self._graph_pools.clear()

    def __enter__(self) -> WorkerResourcePool:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


__all__ = [
    "WorkerResourcePool",
]
