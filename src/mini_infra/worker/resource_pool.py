"""跨常驻 EngineCore 复用的 Worker 侧不可变/无状态资源池（归属 ④ worker data plane）。

核心职责与边界：
- 在同一进程 / 设备内为多个并存常驻 EngineCore 零拷贝共享只读模型权重与单一 CUDA
  graph pool 句柄；
- 每个 EngineCore / ModelRunner 独占自己的 physical block pool（PagedBlockCache），
  不在实例间共享可变 KV 显存，天然保证 prefix cache 与显存测量严格隔离；
- 通过模块级 ContextVar 实现动态作用域，并将「作用域绑定」与「资源生命周期」正交拆离：
  - ``WorkerResourcePool`` 本身仅管理资源缓存与 ``close()``，不操作 ContextVar；
  - 读/写原语仅保留 ``get_active_resource_pool()``（只读）与 ``bind_resource_pool(pool)``
    （只做 ``set`` / ``reset``，绝不触发 ``close()``）；
  - 最外层会话用 ``open_resource_pool()``（创建并绑定，退出时先还原再 ``close()``），
    需要兜底复用的中层入口用 ``ensure_resource_pool()``（有活跃池则复用，否则临时打开）。
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from contextvars import ContextVar

import torch

from mini_infra.device import resolve_device
from mini_infra.model.config import ModelConfig
from mini_infra.model.loader import load_model, resolve_model_directory

_ACTIVE_RESOURCE_POOL: ContextVar[WorkerResourcePool | None] = ContextVar(
    "mini_infra_worker_resource_pool",
    default=None,
)


class WorkerResourcePool:
    """Worker 侧只读权重与 CUDA graph pool 共享池（纯资源生命周期，不操作
    ContextVar）。"""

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
        resolved_dir = model_config.resolved_dir
        if resolved_dir is None:
            dir_key = (model_config.model, model_config.revision)
            if dir_key not in self._resolved_dirs:
                self._resolved_dirs[dir_key] = resolve_model_directory(
                    model_config.model, model_config.revision
                )
            resolved_dir = self._resolved_dirs[dir_key]
        resolved_device = resolve_device(device)
        resolved_dtype = model_config.torch_dtype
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


def get_active_resource_pool() -> WorkerResourcePool | None:
    """返回当前作用域内已激活的 WorkerResourcePool，无活跃作用域时返回 None。"""
    return _ACTIVE_RESOURCE_POOL.get()


@contextmanager
def bind_resource_pool(pool: WorkerResourcePool) -> Iterator[WorkerResourcePool]:
    """将已有 WorkerResourcePool 临时绑定为当前作用域活跃池，退出时仅还原 ContextVar、
    不调用 close()。"""
    token = _ACTIVE_RESOURCE_POOL.set(pool)
    try:
        yield pool
    finally:
        _ACTIVE_RESOURCE_POOL.reset(token)


@contextmanager
def open_resource_pool() -> Iterator[WorkerResourcePool]:
    """创建新的 WorkerResourcePool 并绑定为当前作用域活跃池，退出时先还原作用域再释放
    池内资源。"""
    with closing(WorkerResourcePool()) as pool, bind_resource_pool(pool):
        yield pool


@contextmanager
def ensure_resource_pool() -> Iterator[WorkerResourcePool]:
    """复用当前作用域内已激活的 WorkerResourcePool；若无活跃池则临时打开并在退出时
    还原并释放。"""
    existing = _ACTIVE_RESOURCE_POOL.get()
    if existing is not None:
        yield existing
        return
    with open_resource_pool() as pool:
        yield pool


__all__ = [
    "WorkerResourcePool",
    "bind_resource_pool",
    "ensure_resource_pool",
    "get_active_resource_pool",
    "open_resource_pool",
]
