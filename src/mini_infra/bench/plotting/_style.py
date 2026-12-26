"""Matplotlib 共享绘图原语与样式常量（内部私有模块，延迟加载 Agg 后端）。"""

import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.container import BarContainer
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

SCALE_ORDER: tuple[str, ...] = ("small", "medium", "large")
SCALE_PALETTE: dict[str, str] = {
    "small": "#27ae60",
    "medium": "#2980b9",
    "large": "#e74c3c",
}
SCALE_MARKERS: dict[str, str] = {"small": "o", "medium": "s", "large": "^"}
SCALE_SHORT_NAMES: dict[str, str] = {"small": "S", "medium": "M", "large": "L"}
PHASE_COLORS: dict[str, str] = {
    "prefill": "#e67e22",
    "mixed": "#8e44ad",
    "decode": "#2980b9",
}


def import_pyplot() -> Any:
    """按需初始化无头 Agg 后端并返回 `matplotlib.pyplot`。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def create_panel_grid(
    total_panels: int,
    *,
    ncols: int = 3,
    panel_size: tuple[float, float] = (6.2, 4.4),
) -> tuple["Figure", list["Axes"]]:
    """按面板总数创建自适应多行网格，并自动隐藏末尾多余空白子图。"""
    plt = import_pyplot()
    nrows = math.ceil(total_panels / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
        squeeze=False,
    )
    flat_axes: list[Axes] = list(axes.flatten())
    for extra_ax in flat_axes[total_panels:]:
        extra_ax.set_axis_off()
    return fig, flat_axes


def save_figure(
    fig: "Figure",
    out_path: Path,
    suptitle: str,
    *,
    subtitle: str | None = None,
    suptitle_size: float = 14.0,
) -> None:
    """统一设置总标题、可选副标题、紧凑排版、落盘保存并关闭画布。"""
    plt = import_pyplot()
    fig_height = float(fig.get_figheight())
    has_constrained = fig.get_layout_engine() is not None
    if subtitle:
        top_margin_in = 0.78
        top_rect = max(0.84, 1.0 - top_margin_in / fig_height)
        suptitle_y = 1.0 - 0.14 / fig_height
        subtitle_y = 1.0 - 0.48 / fig_height
        fig.suptitle(suptitle, fontsize=suptitle_size, fontweight="bold", y=suptitle_y)
        fig.text(
            0.5,
            subtitle_y,
            subtitle,
            ha="center",
            va="top",
            fontsize=9.2,
            color="#55606e",
        )
        if has_constrained:
            fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, top_rect))  # type: ignore[union-attr]
        else:
            fig.tight_layout(rect=(0.0, 0.0, 1.0, top_rect))
    else:
        fig.suptitle(suptitle, fontsize=suptitle_size, y=0.995)
        if not has_constrained:
            fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def style_axis(
    ax: "Axes",
    *,
    title: str,
    ylabel: str = "",
    xlabel: str = "",
    title_size: float | None = 10.5,
    grid_alpha: float = 0.45,
    is_dashed_grid: bool = True,
) -> None:
    """统一设置子图标题、坐标轴标签与背景网格。"""
    if title_size is not None:
        ax.set_title(title, fontsize=title_size)
    else:
        ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    if is_dashed_grid:
        ax.grid(True, linestyle="--", alpha=grid_alpha)
    else:
        ax.grid(alpha=grid_alpha)


def apply_version_xticks(
    ax: "Axes",
    labels: Sequence[str],
    *,
    rotation: float = 25.0,
    fontsize: float = 8.5,
) -> None:
    """设置旋转锚定对齐的离散横轴刻度标签。"""
    ax.set_xlabel("")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(
        labels,
        rotation=rotation,
        ha="right",
        rotation_mode="anchor",
        fontsize=fontsize,
    )


def annotate_vertical_bars(
    ax: "Axes",
    bars: "BarContainer | Iterable[Rectangle]",
    *,
    fmt: str = "{:.1f}",
    fontsize: float = 7.5,
    y_offset: float = 2.0,
    should_skip_non_positive: bool = False,
) -> None:
    """在纵向柱状图顶部居中标注数值。"""
    for bar in bars:
        height = bar.get_height()
        if should_skip_non_positive and height <= 0:
            continue
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, y_offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def annotate_horizontal_bars(
    ax: "Axes",
    bars: "BarContainer | Iterable[Rectangle]",
    *,
    fmt: str = "{:.1f}%",
    fontsize: float = 8.0,
    x_offset: float = 3.0,
) -> None:
    """在横向条形图右侧居中标注数值。"""
    for bar in bars:
        width = bar.get_width()
        ax.annotate(
            fmt.format(width),
            xy=(width, bar.get_y() + bar.get_height() / 2),
            xytext=(x_offset, 0),
            textcoords="offset points",
            va="center",
            fontsize=fontsize,
        )
