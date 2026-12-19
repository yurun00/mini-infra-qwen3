"""GPU 测试全局夹具：在每个 GPU 用例结束后回收 Python 引用与 CUDA 缓存显存，防止多模型
串跑时因 CUDACachingAllocator 保留碎片导致跨用例 OOM。"""

import gc
from collections.abc import Iterator

import pytest
import torch


@pytest.fixture(autouse=True)
def _cleanup_cuda_memory() -> Iterator[None]:
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
