"""GPU physical block pool 与 Host cpu offload pool 之间的批量层块拷贝后端（归属 ④
worker data plane）。

三级后端按运行环境自动降级（全栈坚守单一 LBNHC 逐层布局，零转置拷贝）：
1. `cu_memcpy_batch`（CUDA 12.8+ / 13.0 主通路）：原生 ctypes 绑定 libcuda.so.1 的
   `cuMemcpyBatchAsync_v2`（CUDA 13.0 8 参数）或 `cuMemcpyBatchAsync`（CUDA 12.8/12.9
   9 参数），单次 API 调用提交全部 `2 * num_layers * num_runs` 个合并切片至硬件 PCIe
   DMA Copy Engine（0% GPU SM 竞争）；
2. `triton_batch`（CUDA < 12.8 回落/对照通路）：单次 launch Triton Kernel 经 UVA 指针
   批量搬移全部层块切片；
3. `torch_copy`（CPU 路径与无 Triton 兜底）：逐层 coalesced `copy_()`。
"""

from __future__ import annotations

import abc
import ctypes
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only 环境不要求安装 Triton。
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

from mini_infra.device import resolve_device
from mini_infra.worker.kv_connector.cpu_offload_cache import CpuPinnedBlockCache
from mini_infra.worker.paged_block_cache import PagedBlockCache

TransferBackendKind = Literal["cu_memcpy_batch", "triton_batch", "torch_copy"]
TRANSFER_BACKEND_KINDS: tuple[TransferBackendKind, ...] = (
    "cu_memcpy_batch",
    "triton_batch",
    "torch_copy",
)

# CUDA Driver API 版本阈值与枚举常量（对应 cuda.h，供 ctypes 直连 libcuda.so.1）
_MIN_BATCH_MEMCPY_DRIVER_VERSION = 12080  # CUDA 12.8（cuMemcpyBatchAsync）
_CUDA_13_DRIVER_VERSION = 13000  # CUDA 13.0（cuMemcpyBatchAsync_v2）
# 不提供内存位置提示（GPU 显存与 pinned host 内存位置由驱动自识别）
_CU_MEM_LOCATION_TYPE_INVALID = 0
# 源指针严格按 CUDA stream 顺序访问，确保前置 wait_event 生效后再读取
_CU_MEMCPY_SRC_ACCESS_ORDER_STREAM = 1
# 提示驱动优先走硬件 DMA 与 SM 计算并行重叠
_CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE = 1

# ctypes 批量拷贝描述符数组的初始容量（单次超限时按 2 倍动态扩容）
_INITIAL_CTYPES_BATCH_CAPACITY = 256
# Triton 拷贝 Kernel 每轮循环的 tile 搬运字节数（4B 对齐折算 1024 word，非对齐 4096 byte）
_TRITON_COPY_TILE_BYTES = 4096


class _CUMemLocation(ctypes.Structure):
    """对应 CUDA Driver API `CUmemLocation_st`（8 字节对齐）。"""

    _fields_ = [
        ("type", ctypes.c_int),
        ("id", ctypes.c_int),
    ]


class _CUMemcpyAttributes(ctypes.Structure):
    """对应 CUDA Driver API `CUmemcpyAttributes_st`（24 字节）。"""

    _fields_ = [
        ("srcAccessOrder", ctypes.c_int),
        ("srcLocHint", _CUMemLocation),
        ("dstLocHint", _CUMemLocation),
        ("flags", ctypes.c_uint),
    ]


@dataclass(frozen=True)
class _CuMemcpyBatchDriver:
    """已绑定的 libcuda.so.1 `cuMemcpyBatchAsync[_v2]` 句柄。"""

    fn: Any  # ctypes C 函数指针（无静态类型）
    has_fail_idx: bool
    get_error_string_fn: Any  # ctypes C 函数指针（可选）
    driver_version: int


_CACHED_CU_DRIVER: _CuMemcpyBatchDriver | None = None
_HAS_PROBED_CU_DRIVER = False


def _probe_cu_memcpy_batch_driver() -> _CuMemcpyBatchDriver | None:
    """探测并缓存 libcuda.so.1 中的 `cuMemcpyBatchAsync[_v2]` 驱动符号。"""
    global _CACHED_CU_DRIVER, _HAS_PROBED_CU_DRIVER
    if _HAS_PROBED_CU_DRIVER:
        return _CACHED_CU_DRIVER
    _HAS_PROBED_CU_DRIVER = True
    if sys.platform != "linux" or not torch.cuda.is_available():
        return None
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None

    if not hasattr(libcuda, "cuDriverGetVersion"):
        return None
    # CUresult cuDriverGetVersion(int *driverVersion)
    # 输出: driverVersion (int*) 写入驱动版本整数（major*1000 + minor*10，如 13000=13.0）
    # 返回: CUresult (int)，0 表示 CUDA_SUCCESS
    get_driver_ver = libcuda.cuDriverGetVersion
    get_driver_ver.argtypes = [ctypes.POINTER(ctypes.c_int)]
    get_driver_ver.restype = ctypes.c_int
    driver_version = ctypes.c_int(0)
    if get_driver_ver(ctypes.byref(driver_version)) != 0:
        return None
    if driver_version.value < _MIN_BATCH_MEMCPY_DRIVER_VERSION:
        return None

    # CUresult cuGetErrorString(CUresult error, const char **pStr)
    # 输入: error (int) CUDA 错误码
    # 输出: pStr (const char**) 写入驱动静态 C 错误描述字符串指针
    # 返回: CUresult (int)，0 表示 CUDA_SUCCESS
    get_error_string_fn = None
    if hasattr(libcuda, "cuGetErrorString"):
        get_error_string_fn = libcuda.cuGetErrorString
        get_error_string_fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        get_error_string_fn.restype = ctypes.c_int

    # cuMemcpyBatchAsync[_v2] 共用的前 7 个输入参数：
    #   dsts (CUdeviceptr*) / srcs (CUdeviceptr*) / sizes (size_t*): 长度 count 的拷贝表
    #   count (size_t): 本批拷贝条目总数
    #   attrs (CUmemcpyAttributes*) / attrsIdxs (size_t*) / numAttrs (size_t): 分段属性
    common_args = [
        ctypes.POINTER(ctypes.c_uint64),  # dsts
        ctypes.POINTER(ctypes.c_uint64),  # srcs
        ctypes.POINTER(ctypes.c_size_t),  # sizes
        ctypes.c_size_t,  # count
        ctypes.POINTER(_CUMemcpyAttributes),  # attrs
        ctypes.POINTER(ctypes.c_size_t),  # attrsIdxs
        ctypes.c_size_t,  # numAttrs
    ]
    if driver_version.value >= _CUDA_13_DRIVER_VERSION and hasattr(
        libcuda, "cuMemcpyBatchAsync_v2"
    ):
        # CUDA 13.0+ 8 参数版：CUresult cuMemcpyBatchAsync_v2(..., CUstream hStream)
        # 尾部输入: hStream (void*) 目标 CUDA stream 句柄
        # 返回: CUresult (int)，0 表示 CUDA_SUCCESS
        fn = libcuda.cuMemcpyBatchAsync_v2
        fn.argtypes = [*common_args, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        _CACHED_CU_DRIVER = _CuMemcpyBatchDriver(
            fn=fn,
            has_fail_idx=False,
            get_error_string_fn=get_error_string_fn,
            driver_version=driver_version.value,
        )
        return _CACHED_CU_DRIVER

    if hasattr(libcuda, "cuMemcpyBatchAsync"):
        # CUDA 12.8/12.9 9 参数版：
        #   CUresult cuMemcpyBatchAsync(..., size_t *failIdx, CUstream hStream)
        # 尾部输出: failIdx (size_t*) 失败时写入出错拷贝条目的下标
        # 尾部输入: hStream (void*) 目标 CUDA stream 句柄
        # 返回: CUresult (int)，0 表示 CUDA_SUCCESS
        fn = libcuda.cuMemcpyBatchAsync
        fn.argtypes = [*common_args, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p]
        fn.restype = ctypes.c_int
        _CACHED_CU_DRIVER = _CuMemcpyBatchDriver(
            fn=fn,
            has_fail_idx=True,
            get_error_string_fn=get_error_string_fn,
            driver_version=driver_version.value,
        )
        return _CACHED_CU_DRIVER

    return None


def coalesce_block_pairs(
    src_block_ids: Sequence[int],
    dst_block_ids: Sequence[int],
) -> tuple[tuple[int, int, int], ...]:
    """将等长的源/目标物理块 ID 序列合并为连续区间 `(src_start, dst_start, count)`。

    仅当相邻元素的 `src_block_id` 与 `dst_block_id` 同步递增 +1 时合并，以最大化单笔
    DMA / 切片拷贝长度并保证物理寻址语义严格等价。
    """
    if len(src_block_ids) != len(dst_block_ids):
        raise ValueError(
            "src_block_ids 与 dst_block_ids 长度必须一致："
            f"{len(src_block_ids)} != {len(dst_block_ids)}"
        )
    if not src_block_ids:
        return ()

    runs: list[tuple[int, int, int]] = []
    run_src_start = src_block_ids[0]
    run_dst_start = dst_block_ids[0]
    run_count = 1
    for src_block_id, dst_block_id in zip(src_block_ids[1:], dst_block_ids[1:]):
        if (
            src_block_id == run_src_start + run_count
            and dst_block_id == run_dst_start + run_count
        ):
            run_count += 1
        else:
            runs.append((run_src_start, run_dst_start, run_count))
            run_src_start = src_block_id
            run_dst_start = dst_block_id
            run_count = 1
    runs.append((run_src_start, run_dst_start, run_count))
    return tuple(runs)


def _validate_cache_pair(
    gpu_cache: PagedBlockCache, cpu_cache: CpuPinnedBlockCache
) -> tuple[torch.device, int]:
    """校验 GPU physical block pool 与 Host cpu offload pool 的几何与连续性契约，返回
    `(gpu_device, layer_block_nbytes)`。"""
    gpu_spec = gpu_cache.spec
    cpu_spec = cpu_cache.spec
    if (
        gpu_spec.num_layers != cpu_spec.num_layers
        or gpu_spec.block_size != cpu_spec.block_size
        or gpu_spec.num_kv_heads != cpu_spec.num_kv_heads
        or gpu_spec.head_dim != cpu_spec.head_dim
        or gpu_spec.element_size != cpu_spec.element_size
    ):
        raise ValueError(
            f"gpu_cache 与 cpu_cache 块几何规格不一致：gpu={gpu_spec}, cpu={cpu_spec}"
        )

    gpu_device = gpu_cache.kv_pools[0][0].device
    gpu_dtype = gpu_cache.kv_pools[0][0].dtype
    if gpu_dtype != cpu_cache.dtype:
        raise ValueError(
            f"gpu_cache 与 cpu_cache dtype 不一致：{gpu_dtype} != {cpu_cache.dtype}"
        )

    layer_block_nbytes = (
        gpu_spec.block_size
        * gpu_spec.num_kv_heads
        * gpu_spec.head_dim
        * gpu_spec.element_size
    )
    for layer_idx in range(gpu_spec.num_layers):
        gpu_k, gpu_v = gpu_cache.kv_pools[layer_idx]
        cpu_k, cpu_v = cpu_cache.kv_pools[layer_idx]
        for pool in (gpu_k, gpu_v, cpu_k, cpu_v):
            if not pool.is_contiguous():
                raise ValueError(
                    f"layer_idx={layer_idx} KV pool 必须内存连续，严禁隐式拷贝"
                )
            if pool.stride(0) * pool.element_size() != layer_block_nbytes:
                raise ValueError(
                    f"layer_idx={layer_idx} 块字节步长异常："
                    f"{pool.stride(0) * pool.element_size()} != {layer_block_nbytes}"
                )
    return gpu_device, layer_block_nbytes


def _flatten_pool_base_ptrs(
    kv_pools: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[int, ...]:
    """按 [k_0, v_0, k_1, v_1, ...] 展平全部层的起始内存地址。"""
    ptrs: list[int] = []
    for key_pool, value_pool in kv_pools:
        ptrs.append(key_pool.data_ptr())
        ptrs.append(value_pool.data_ptr())
    return tuple(ptrs)


class BatchCopyBackend(abc.ABC):
    """GPU physical block pool 与 Host cpu offload pool 双向批量块拷贝后端抽象。"""

    __slots__ = ()

    @property
    @abc.abstractmethod
    def backend_name(self) -> TransferBackendKind:
        """返回后端规范名（cu_memcpy_batch / triton_batch / torch_copy）。"""

    @abc.abstractmethod
    def copy_blocks(
        self,
        src_block_ids: Sequence[int],
        dst_block_ids: Sequence[int],
        *,
        is_h2d: bool,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """执行一批物理块的 H2D（CPU -> GPU）或 D2H（GPU -> CPU）拷贝。

        - `is_h2d=True` ：`src_block_ids` 为 CPU 块号，`dst_block_ids` 为 GPU 块号；
        - `is_h2d=False`：`src_block_ids` 为 GPU 块号，`dst_block_ids` 为 CPU 块号。
        """

    @abc.abstractmethod
    def close(self) -> None:
        """释放后端持有的辅助资源（幂等）。"""


class CuMemcpyBatchCopyBackend(BatchCopyBackend):
    """CUDA 12.8+ / 13.0 原生 `cuMemcpyBatchAsync[_v2]` 硬件批量 DMA 后端。

    将全部 `2 * num_layers * num_runs` 个合并切片打包进单次驱动调用，由硬件 PCIe DMA
    Copy Engine 异步执行（0% GPU SM 竞争，与计算流真重叠）。
    """

    def __init__(
        self, gpu_cache: PagedBlockCache, cpu_cache: CpuPinnedBlockCache
    ) -> None:
        gpu_device, layer_block_nbytes = _validate_cache_pair(gpu_cache, cpu_cache)
        if gpu_device.type != "cuda":
            raise RuntimeError(
                f"CuMemcpyBatchCopyBackend 仅支持 CUDA 设备，实际为 {gpu_device}"
            )
        driver = _probe_cu_memcpy_batch_driver()
        if driver is None:
            raise RuntimeError(
                "当前环境不支持 cuMemcpyBatchAsync（需 Linux + CUDA 驱动 >= 12.8）"
            )

        self._device = gpu_device
        self._driver = driver
        self._layer_block_nbytes = layer_block_nbytes
        self._gpu_base_ptrs = _flatten_pool_base_ptrs(gpu_cache.kv_pools)
        self._cpu_base_ptrs = _flatten_pool_base_ptrs(cpu_cache.kv_pools)
        # 保持对底层池对象的强引用，防止传输期间池内存被提前回收
        self._gpu_cache: PagedBlockCache | None = gpu_cache
        self._cpu_cache: CpuPinnedBlockCache | None = cpu_cache

        self._capacity = max(_INITIAL_CTYPES_BATCH_CAPACITY, len(self._gpu_base_ptrs))
        self._dsts_buf = (ctypes.c_uint64 * self._capacity)()
        self._srcs_buf = (ctypes.c_uint64 * self._capacity)()
        self._sizes_buf = (ctypes.c_size_t * self._capacity)()
        self._attr = _CUMemcpyAttributes(
            srcAccessOrder=_CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            srcLocHint=_CUMemLocation(_CU_MEM_LOCATION_TYPE_INVALID, 0),
            dstLocHint=_CUMemLocation(_CU_MEM_LOCATION_TYPE_INVALID, 0),
            flags=_CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE,
        )
        self._attr_idxs = (ctypes.c_size_t * 1)(0)
        self._fail_idx = ctypes.c_size_t(0)

    @classmethod
    def is_available(cls) -> bool:
        """当前环境是否支持 CUDA 12.8+ / 13.0 `cuMemcpyBatchAsync[_v2]`。"""
        return _probe_cu_memcpy_batch_driver() is not None

    @property
    def backend_name(self) -> TransferBackendKind:
        return "cu_memcpy_batch"

    def _ensure_capacity(self, required: int) -> None:
        if required <= self._capacity:
            return
        new_capacity = max(required, self._capacity * 2)
        self._dsts_buf = (ctypes.c_uint64 * new_capacity)()
        self._srcs_buf = (ctypes.c_uint64 * new_capacity)()
        self._sizes_buf = (ctypes.c_size_t * new_capacity)()
        self._capacity = new_capacity

    def _format_cuda_error(self, error_code: int) -> str:
        if self._driver.get_error_string_fn is None:
            return f"CUresult={error_code}"
        err_ptr = ctypes.c_char_p()
        if (
            self._driver.get_error_string_fn(error_code, ctypes.byref(err_ptr)) == 0
            and err_ptr.value is not None
        ):
            return err_ptr.value.decode("utf-8", errors="replace")
        return f"CUresult={error_code}"

    def copy_blocks(
        self,
        src_block_ids: Sequence[int],
        dst_block_ids: Sequence[int],
        *,
        is_h2d: bool,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        runs = coalesce_block_pairs(src_block_ids, dst_block_ids)
        if not runs:
            return

        src_base_ptrs = self._cpu_base_ptrs if is_h2d else self._gpu_base_ptrs
        dst_base_ptrs = self._gpu_base_ptrs if is_h2d else self._cpu_base_ptrs
        num_pools = len(src_base_ptrs)
        total_copies = num_pools * len(runs)
        self._ensure_capacity(total_copies)

        dsts_buf = self._dsts_buf
        srcs_buf = self._srcs_buf
        sizes_buf = self._sizes_buf
        block_nbytes = self._layer_block_nbytes

        entry_idx = 0
        for src_start, dst_start, count in runs:
            src_offset = src_start * block_nbytes
            dst_offset = dst_start * block_nbytes
            copy_nbytes = count * block_nbytes
            for pool_idx in range(num_pools):
                srcs_buf[entry_idx] = src_base_ptrs[pool_idx] + src_offset
                dsts_buf[entry_idx] = dst_base_ptrs[pool_idx] + dst_offset
                sizes_buf[entry_idx] = copy_nbytes
                entry_idx += 1

        target_stream = (
            stream if stream is not None else torch.cuda.current_stream(self._device)
        )
        stream_handle = ctypes.c_void_p(target_stream.cuda_stream)
        if self._driver.has_fail_idx:
            self._fail_idx.value = 0
            rc = self._driver.fn(
                dsts_buf,
                srcs_buf,
                sizes_buf,
                total_copies,
                ctypes.byref(self._attr),
                self._attr_idxs,
                1,
                ctypes.byref(self._fail_idx),
                stream_handle,
            )
        else:
            rc = self._driver.fn(
                dsts_buf,
                srcs_buf,
                sizes_buf,
                total_copies,
                ctypes.byref(self._attr),
                self._attr_idxs,
                1,
                stream_handle,
            )
        if rc != 0:
            err_msg = self._format_cuda_error(rc)
            fail_suffix = (
                f", fail_idx={self._fail_idx.value}" if self._driver.has_fail_idx else ""
            )
            raise RuntimeError(
                f"cuMemcpyBatchAsync 执行失败（rc={rc}{fail_suffix}）：{err_msg}"
            )

    def close(self) -> None:
        self._gpu_cache = None
        self._cpu_cache = None


if triton is not None:

    @triton.jit
    def _transfer_kv_blocks_batch_kernel(
        src_pool_ptrs,
        dst_pool_ptrs,
        src_block_ids,
        dst_block_ids,
        KV_BLOCK_NBYTES: tl.constexpr,
        UNITS_PER_KV_BLOCK: tl.constexpr,
        TILE_UNITS: tl.constexpr,
        IS_WORD_ALIGNED: tl.constexpr,
    ):
        """批量跨层块拷贝 Triton Kernel（Grid: (num_blocks, 2 * num_layers)）。

        经 CUDA UVA 统一虚拟地址直接按块搬移同构 LBNHC 逐层池中的整块数据；
        当 `KV_BLOCK_NBYTES % 4 == 0` 时按 32-bit 字向量化搬移，否则退化至逐字节搬移。
        """
        block_pos = tl.program_id(0)
        pool_idx = tl.program_id(1)
        src_block_id = tl.load(src_block_ids + block_pos).to(tl.int64)
        dst_block_id = tl.load(dst_block_ids + block_pos).to(tl.int64)
        src_base = tl.load(src_pool_ptrs + pool_idx).to(tl.int64)
        dst_base = tl.load(dst_pool_ptrs + pool_idx).to(tl.int64)

        unit_ptr_type = tl.pointer_type(tl.int32 if IS_WORD_ALIGNED else tl.uint8)
        src_ptr = (src_base + src_block_id * KV_BLOCK_NBYTES).to(unit_ptr_type)
        dst_ptr = (dst_base + dst_block_id * KV_BLOCK_NBYTES).to(unit_ptr_type)

        for offset in tl.range(0, UNITS_PER_KV_BLOCK, TILE_UNITS):
            unit_offsets = offset + tl.arange(0, TILE_UNITS)
            is_in_bounds = unit_offsets < UNITS_PER_KV_BLOCK
            values = tl.load(src_ptr + unit_offsets, mask=is_in_bounds)
            tl.store(dst_ptr + unit_offsets, values, mask=is_in_bounds)


class TritonBatchCopyBackend(BatchCopyBackend):
    """基于单次 launch Triton UVA Kernel 的批量层块拷贝后端（CUDA < 12.8 回落与对照）。"""

    def __init__(
        self, gpu_cache: PagedBlockCache, cpu_cache: CpuPinnedBlockCache
    ) -> None:
        if triton is None:
            raise RuntimeError("TritonBatchCopyBackend 需要安装 Triton")
        gpu_device, layer_block_nbytes = _validate_cache_pair(gpu_cache, cpu_cache)
        if gpu_device.type != "cuda":
            raise RuntimeError(
                f"TritonBatchCopyBackend 仅支持 CUDA 设备，实际为 {gpu_device}"
            )
        if not cpu_cache.is_pinned:
            raise ValueError(
                "TritonBatchCopyBackend 依赖 CUDA UVA 页锁定主机内存（is_pinned=True）"
            )

        self._device = gpu_device
        self._layer_block_nbytes = layer_block_nbytes
        self._is_word_aligned = layer_block_nbytes % 4 == 0
        copy_unit_bytes = 4 if self._is_word_aligned else 1
        self._units_per_kv_block = layer_block_nbytes // copy_unit_bytes
        self._tile_units = _TRITON_COPY_TILE_BYTES // copy_unit_bytes
        # 逐层 K/V 基址常驻 GPU（[2 * num_layers], int64, contiguous）
        self._gpu_ptrs_gpu: torch.Tensor | None = torch.tensor(
            _flatten_pool_base_ptrs(gpu_cache.kv_pools),
            dtype=torch.int64,
            device=gpu_device,
        )
        self._cpu_ptrs_gpu: torch.Tensor | None = torch.tensor(
            _flatten_pool_base_ptrs(cpu_cache.kv_pools),
            dtype=torch.int64,
            device=gpu_device,
        )
        self._num_pools = len(gpu_cache.kv_pools) * 2
        self._gpu_cache: PagedBlockCache | None = gpu_cache
        self._cpu_cache: CpuPinnedBlockCache | None = cpu_cache

    @classmethod
    def is_available(cls) -> bool:
        """当前环境是否支持 Triton CUDA UVA 批量拷贝。"""
        return triton is not None and torch.cuda.is_available()

    @property
    def backend_name(self) -> TransferBackendKind:
        return "triton_batch"

    def copy_blocks(
        self,
        src_block_ids: Sequence[int],
        dst_block_ids: Sequence[int],
        *,
        is_h2d: bool,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        if len(src_block_ids) != len(dst_block_ids):
            raise ValueError(
                "src_block_ids 与 dst_block_ids 长度必须一致："
                f"{len(src_block_ids)} != {len(dst_block_ids)}"
            )
        if not src_block_ids:
            return
        assert self._gpu_ptrs_gpu is not None and self._cpu_ptrs_gpu is not None

        src_ptrs = self._cpu_ptrs_gpu if is_h2d else self._gpu_ptrs_gpu
        dst_ptrs = self._gpu_ptrs_gpu if is_h2d else self._cpu_ptrs_gpu
        target_stream = (
            stream if stream is not None else torch.cuda.current_stream(self._device)
        )
        with torch.cuda.stream(target_stream):
            # 在目标流上独立构造 1D 块号张量，确保 load_stream 与 store_stream 并发零竞态
            src_ids_gpu = torch.tensor(
                src_block_ids, dtype=torch.int64, device=self._device
            )
            dst_ids_gpu = torch.tensor(
                dst_block_ids, dtype=torch.int64, device=self._device
            )
            _transfer_kv_blocks_batch_kernel[(len(src_block_ids), self._num_pools)](
                src_ptrs,
                dst_ptrs,
                src_ids_gpu,
                dst_ids_gpu,
                KV_BLOCK_NBYTES=self._layer_block_nbytes,
                UNITS_PER_KV_BLOCK=self._units_per_kv_block,
                TILE_UNITS=self._tile_units,
                IS_WORD_ALIGNED=self._is_word_aligned,
            )

    def close(self) -> None:
        self._gpu_ptrs_gpu = None
        self._cpu_ptrs_gpu = None
        self._gpu_cache = None
        self._cpu_cache = None


class TorchSliceCopyBackend(BatchCopyBackend):
    """纯 PyTorch 逐层 coalesced `copy_()` 兜底后端（支撑 CPU 路径与无 Triton 回落）。"""

    def __init__(
        self, gpu_cache: PagedBlockCache, cpu_cache: CpuPinnedBlockCache
    ) -> None:
        gpu_device, _ = _validate_cache_pair(gpu_cache, cpu_cache)
        self._device = gpu_device
        self._is_cuda = gpu_device.type == "cuda"
        self._gpu_cache: PagedBlockCache | None = gpu_cache
        self._cpu_cache: CpuPinnedBlockCache | None = cpu_cache

    @property
    def backend_name(self) -> TransferBackendKind:
        return "torch_copy"

    def copy_blocks(
        self,
        src_block_ids: Sequence[int],
        dst_block_ids: Sequence[int],
        *,
        is_h2d: bool,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        runs = coalesce_block_pairs(src_block_ids, dst_block_ids)
        if not runs:
            return
        assert self._gpu_cache is not None and self._cpu_cache is not None
        src_pools = self._cpu_cache.kv_pools if is_h2d else self._gpu_cache.kv_pools
        dst_pools = self._gpu_cache.kv_pools if is_h2d else self._cpu_cache.kv_pools

        if self._is_cuda:
            target_stream = (
                stream if stream is not None else torch.cuda.current_stream(self._device)
            )
            with torch.cuda.stream(target_stream):
                for src_start, dst_start, count in runs:
                    src_end = src_start + count
                    dst_end = dst_start + count
                    for (src_k, src_v), (dst_k, dst_v) in zip(src_pools, dst_pools):
                        dst_k[dst_start:dst_end].copy_(
                            src_k[src_start:src_end], non_blocking=True
                        )
                        dst_v[dst_start:dst_end].copy_(
                            src_v[src_start:src_end], non_blocking=True
                        )
        else:
            for src_start, dst_start, count in runs:
                src_end = src_start + count
                dst_end = dst_start + count
                for (src_k, src_v), (dst_k, dst_v) in zip(src_pools, dst_pools):
                    dst_k[dst_start:dst_end].copy_(src_k[src_start:src_end])
                    dst_v[dst_start:dst_end].copy_(src_v[src_start:src_end])

    def close(self) -> None:
        self._gpu_cache = None
        self._cpu_cache = None


def available_batch_copy_backends(
    device: torch.device | str,
    *,
    is_pinned: bool = True,
) -> tuple[TransferBackendKind, ...]:
    """按自动选择优先级返回目标设备当前可用的批量拷贝后端列表。

    - 非 CUDA 设备：仅返回 `("torch_copy",)`；
    - CUDA 设备：按 `cu_memcpy_batch`（CUDA 12.8+/13.0）-> `triton_batch`（需
      `is_pinned=True`）-> `torch_copy` 顺序列出当前驱动与环境支持的全部后端。
    """
    resolved_device = resolve_device(device)
    if resolved_device.type != "cuda":
        return ("torch_copy",)
    available: list[TransferBackendKind] = []
    if CuMemcpyBatchCopyBackend.is_available():
        available.append("cu_memcpy_batch")
    if is_pinned and TritonBatchCopyBackend.is_available():
        available.append("triton_batch")
    available.append("torch_copy")
    return tuple(available)


def create_batch_copy_backend(
    gpu_cache: PagedBlockCache,
    cpu_cache: CpuPinnedBlockCache,
    *,
    preferred_backend: TransferBackendKind | None = None,
) -> BatchCopyBackend:
    """按运行环境与可选显式偏好构造批量层块拷贝后端。

    自动选择优先级与 `available_batch_copy_backends` 严格同源：
    - 非 CUDA 设备：`torch_copy`；
    - CUDA 设备：`cu_memcpy_batch`（CUDA 12.8+/13.0）-> `triton_batch`（pinned）->
      `torch_copy`。

    TODO(adaptive-batch-copy): 当前在初始化期静态固定单一后端；后续可同时持有
    `cu_memcpy_batch` 与 `triton_batch`，在每次 `copy_blocks` 运行期按合并后切片
    字节大小动态分流（离散小块走 Triton 快路径，大块/重叠期走硬件 DMA）。
    """
    backend_kind = (
        preferred_backend
        if preferred_backend is not None
        else available_batch_copy_backends(
            gpu_cache.kv_pools[0][0].device,
            is_pinned=cpu_cache.is_pinned,
        )[0]
    )
    if backend_kind == "cu_memcpy_batch":
        return CuMemcpyBatchCopyBackend(gpu_cache, cpu_cache)
    if backend_kind == "triton_batch":
        return TritonBatchCopyBackend(gpu_cache, cpu_cache)
    if backend_kind == "torch_copy":
        return TorchSliceCopyBackend(gpu_cache, cpu_cache)
    raise ValueError(f"未知批量拷贝后端：{backend_kind!r}")


__all__ = [
    "BatchCopyBackend",
    "CuMemcpyBatchCopyBackend",
    "TRANSFER_BACKEND_KINDS",
    "TorchSliceCopyBackend",
    "TransferBackendKind",
    "TritonBatchCopyBackend",
    "available_batch_copy_backends",
    "coalesce_block_pairs",
    "create_batch_copy_backend",
]
