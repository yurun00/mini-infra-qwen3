"""KV 异步传输控制面与数据面共享线协议（栈下纯 CPU 协议模块，零 torch 依赖）。

本模块仅承载跨 `core/`（control plane）与 `worker/`（data plane）单步往返的不可变纯
Python 线协议结构，只含不透明 `job_id`、物理块索引与计时/计数标量，不感知 `request_idx`
或业务请求状态，且严禁反向依赖五层运行时栈或 `torch`。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class LoadJobSpec:
    """单笔 CPU -> GPU KV 块加载作业规格（仅含物理块 ID 与同步/异步模式）。"""

    job_id: int
    cpu_block_ids: tuple[int, ...]
    gpu_block_ids: tuple[int, ...]
    is_async: bool

    def __post_init__(self) -> None:
        if not self.cpu_block_ids:
            raise ValueError("LoadJobSpec 块列表不能为空")
        if len(self.cpu_block_ids) != len(self.gpu_block_ids):
            raise ValueError(
                "LoadJobSpec 的 cpu_block_ids 与 gpu_block_ids 长度必须一致："
                f"{len(self.cpu_block_ids)} != {len(self.gpu_block_ids)}"
            )


@dataclass(frozen=True)
class StoreJobSpec:
    """单笔 GPU -> CPU KV 块卸载作业规格（仅含物理块 ID）。

    Store 不在当前步前向关键路径上，恒为异步后台拷贝（由 pin 与 delay free blocks 保障
    并发安全），因此不设 `is_async` 字段。
    """

    job_id: int
    gpu_block_ids: tuple[int, ...]
    cpu_block_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.gpu_block_ids:
            raise ValueError("StoreJobSpec 块列表不能为空")
        if len(self.gpu_block_ids) != len(self.cpu_block_ids):
            raise ValueError(
                "StoreJobSpec 的 gpu_block_ids 与 cpu_block_ids 长度必须一致："
                f"{len(self.gpu_block_ids)} != {len(self.cpu_block_ids)}"
            )


@dataclass(frozen=True)
class KVConnectorMetadata:
    """控制面经 SchedulerOutput 单次下发给数据面的本步 KV 传输计划。

    TODO(pd-disaggregation): 当前字段绑定 CPU Offloading 的 `LoadJobSpec` /
    `StoreJobSpec`（含 `cpu_block_ids`）；后续接入 PD 分离时，将 `KVConnectorMetadata`
    泛化为各后端可扩展的抽象/联合协议。
    """

    load_jobs: tuple[LoadJobSpec, ...] = ()
    store_jobs: tuple[StoreJobSpec, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.load_jobs and not self.store_jobs


@dataclass(frozen=True)
class KVConnectorOutput:
    """数据面经 ModelRunnerOutput 单次回报给控制面的 KV 传输完成事件与旁路统计。

    `load_submit_ms` 与 `store_submit_ms` 为本步已回报完成作业对应的 Host 侧提交耗时
    （ms）；`wait_ms` 为本步前台因等待传输产生的总阻塞等待耗时（含 `sync_load` 阻塞
    计算流的等待及 0-token 空步/排空的阻塞等待，ms）。

    TODO(kv-transfer-fault-tolerance): 当前本地 DRAM 拷贝假设传输必然成功；后续接入
    NVMe / 远端缓存或 PD 分离时，可增补 `invalid_block_ids`（或失败作业列表）回报
    加载失败，供调度器借助 `delay cache blocks` 优雅回退 `cache_length` 并回队重算。
    """

    finished_load_job_ids: tuple[int, ...] = ()
    finished_store_job_ids: tuple[int, ...] = ()
    load_transfer_ms: float = 0.0
    store_transfer_ms: float = 0.0
    loaded_blocks: int = 0
    stored_blocks: int = 0
    wait_ms: float = 0.0
    load_submit_ms: float = 0.0
    store_submit_ms: float = 0.0

    @property
    def has_finished_jobs(self) -> bool:
        return bool(self.finished_load_job_ids or self.finished_store_job_ids)


__all__ = [
    "KVConnectorMetadata",
    "KVConnectorOutput",
    "LoadJobSpec",
    "StoreJobSpec",
]
