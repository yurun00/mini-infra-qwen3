"""数据面 KV Connector 抽象契约（归属 ④ worker data plane，零 core 依赖）。"""

from __future__ import annotations

import abc

from mini_infra.kv_transfer import KVConnectorMetadata, KVConnectorOutput


class KVConnectorWorker(abc.ABC):
    """数据面 KV 异步传输执行器抽象契约（与控制面 KVConnectorScheduler 配对）。

    只消费栈下纯 CPU 线协议（KVConnectorMetadata）并产出 KVConnectorOutput，
    不感知 request_idx 或业务请求状态；生命周期由 Worker 托管并在
    Worker.execute_model() 内完成单趟闭环编排。

    TODO(layerwise-pipelining): 当前仅实现步级重叠（步前 `start_load_kv` 批量
    H2D、步尾 `start_save_kv` 批量 D2H）；后续可扩展逐层钩子
    `wait_for_layer_load(layer_idx)` 与 `save_kv_layer(layer_idx)`，复用既有
    LBNHC 逐层布局在每层 Attention 前后按层同步/发起 DMA，进一步压缩无并发重叠
    时的单请求 TTFT 并提早释放 delay free blocks。
    """

    __slots__ = ()

    @property
    @abc.abstractmethod
    def transfer_backend(self) -> str:
        """当前实际启用的批量拷贝后端名称（cu_memcpy_batch / triton_batch /
        torch_copy）。"""

    @abc.abstractmethod
    def bind_connector_metadata(self, metadata: KVConnectorMetadata) -> None:
        """绑定本步下发的 KVConnectorMetadata（须与 clear_connector_metadata 配对）。"""

    @abc.abstractmethod
    def clear_connector_metadata(self) -> None:
        """清除本步已绑定的 KVConnectorMetadata。"""

    @abc.abstractmethod
    def start_load_kv(self, *, should_defer_async: bool = False) -> None:
        """按已绑定元数据发射本步 Load 作业（sync_load 立即发射并注入 wait_event）。

        should_defer_async=True 时暂存 async_load 并在步前捕获 compute_stream 屏障事件，
        待当步 `prepare_step()` 之后（Eager 步）或前向发射之后、同步之前（CUDA Graph 步）
        经 `flush_deferred_async_loads()` 并发提交，兼顾消除 CUDA Graph 步的 CPU 填表气泡
        与避免 Eager 步延迟发射 DMA。
        """

    @abc.abstractmethod
    def flush_deferred_async_loads(self) -> None:
        """发射此前由 `start_load_kv(should_defer_async=True)` 暂存的 async_load 作业。"""

    @abc.abstractmethod
    def start_save_kv(self) -> None:
        """按已绑定元数据在当前步前向之后发射本步全部异步 Store 作业。"""

    @abc.abstractmethod
    def get_finished(self, *, should_wait_if_idle: bool = False) -> KVConnectorOutput:
        """非阻塞轮询已完成的 Load / Store 作业并汇总旁路计时与计数。

        should_wait_if_idle=True（0-token 纯传输等待步）：若当前无新完成作业且仍有在途
        传输，阻塞等待最早提交的一笔在途传输完成以防空转，并记录 wait_ms。
        """

    @abc.abstractmethod
    def wait_for_all_transfers(self) -> KVConnectorOutput:
        """排空全部在途 Load / Store 作业并返回最终完成事件（供 EngineCore 收尾）。"""

    @abc.abstractmethod
    def close(self) -> None:
        """确定性排空在途传输并释放资源（幂等）。"""


__all__ = ["KVConnectorWorker"]
