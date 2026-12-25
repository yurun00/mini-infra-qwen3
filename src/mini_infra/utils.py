"""通用工具模块：包含分位数计算与穷尽性断言等基础辅助函数。"""

import math
from collections.abc import Sequence
from typing import NoReturn


def assert_never(value: NoReturn) -> NoReturn:
    """穷尽匹配守卫（Python 3.10 兼容版 `typing.assert_never`）。"""
    raise AssertionError(f"不可达分支: {value!r}")


def percentile(values: Sequence[float], percent: int | float) -> float:
    """使用 nearest-rank 定义计算小样本延迟分位数。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(len(ordered) * percent / 100))
    return ordered[min(rank, len(ordered)) - 1]


__all__ = [
    "assert_never",
    "percentile",
]
