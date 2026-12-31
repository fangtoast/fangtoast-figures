"""Reusable publication-style plotting helpers for the 2026 modeling contest."""

# Purpose: Provide one deterministic Chinese-capable Matplotlib style for contest figures.
# Author: fangtoast
# Copyright (c) 2026 fangtoast. Licensed under MIT.

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np

SEQUENTIAL_CMAP = DIVERGING_CMAP = None
JOURNAL_COLORS = [
    "#1D469E",
    "#EF8249",
    "#56BDDA",
    "#9E3282",
    "#E8B368",
    "#52399E",
    "#008BED",
    "#894FB9",
]
JOURNAL_PASTELS = [
    "#90A8DB",
    "#ECC0A9",
    "#ADD8E4",
    "#DB9ECB",
    "#E9D4B6",
    "#B1A3DB",
    "#7FBEEB",
    "#C5AADB",
]


@dataclass(frozen=True)
class ColorScheme:
    """One centrally controlled palette for a complete figure or gallery."""

    name: str
    colors: tuple[str, ...]
    pastels: tuple[str, ...]
    negative: str
    positive: str
    neutral: str = "#E6E6E6"
    accent: str = "#F2C14E"


COLOR_SCHEMES = {
    "journal": ColorScheme(
        "journal",
        tuple(JOURNAL_COLORS),
        tuple(JOURNAL_PASTELS),
        negative="#1D469E",
        positive="#EF8249",
    ),
    "regression": ColorScheme(
        "regression",
        ("#2A7FB8", "#E58B2B", "#63B764", "#C1357A", "#D07A39"),
        ("#B9D7EA", "#F3CF9D", "#C9E7C8", "#E8B6D0", "#EBC5A8"),
        negative="#2A7FB8",
        positive="#C1357A",
    ),
    "teal_rose": ColorScheme(
        "teal_rose",
        ("#49A69A", "#AF3545", "#7ABCB3", "#D48791", "#335C67"),
        ("#CBE5E1", "#EBC7CC", "#D9EEEB", "#F3DDE0", "#CBD8DC"),
        negative="#49A69A",
        positive="#AF3545",
    ),
    "blue_rose": ColorScheme(
        "blue_rose",
        ("#2F80B7", "#C75C63", "#74A9CF", "#E39A9F", "#234E70"),
        ("#C5DEEE", "#EFCFD1", "#DCEBF4", "#F7E5E6", "#C8D6E0"),
        negative="#2F80B7",
        positive="#C75C63",
    ),
    "blue_gold": ColorScheme(
        "blue_gold",
        ("#2E5C8A", "#D8A33D", "#6E91B5", "#E8C77F", "#173A5E"),
        ("#C8D8E7", "#F1E0B8", "#DDE6EF", "#F7EDD7", "#C2CEDA"),
        negative="#2E5C8A",
        positive="#D8A33D",
    ),
    "orange_purple": ColorScheme(
        "orange_purple",
        ("#E47D1B", "#5A3E92", "#F0A65A", "#8A70B5", "#A64B00"),
        ("#F6D7B8", "#D8CFE8", "#FAE7D3", "#E9E3F1", "#E9C7AA"),
        negative="#E47D1B",
        positive="#5A3E92",
    ),
    "rainbow": ColorScheme(
        "rainbow",
        ("#3558B8", "#C28496", "#CA234A", "#D6B85F", "#588B63"),
        ("#B7C5EA", "#E4CBD3", "#F0B8C5", "#EFE1AF", "#C6DDCB"),
        negative="#3558B8",
        positive="#CA234A",
    ),
}


def available_color_schemes() -> tuple[str, ...]:
    """Return stable palette names accepted by plotting entrypoints."""

    return tuple(COLOR_SCHEMES)


def get_color_scheme(palette: str | ColorScheme = "journal") -> ColorScheme:
    """Resolve a registered name or pass through a custom scheme."""

    if isinstance(palette, ColorScheme):
        return palette
    try:
        return COLOR_SCHEMES[palette]
    except KeyError as error:
        choices = ", ".join(available_color_schemes())
        raise ValueError(f"未知配色方案 {palette!r}；可选：{choices}") from error


PALETTE = {
    "blue_main": JOURNAL_COLORS[0],
    "blue_secondary": JOURNAL_COLORS[6],
    "blue_light": JOURNAL_PASTELS[0],
    "green_light": JOURNAL_PASTELS[2],
    "green_mid": JOURNAL_COLORS[2],
    "green_strong": "#3F8C78",
    "red_light": JOURNAL_PASTELS[1],
    "red_mid": JOURNAL_COLORS[1],
    "red_strong": JOURNAL_COLORS[1],
    "neutral_light": "#E6E6E6",
    "neutral": "#8A8A8A",
    "neutral_dark": "#3A3A3A",
    "teal": JOURNAL_COLORS[2],
    "violet": JOURNAL_COLORS[5],
    "gold": JOURNAL_COLORS[4],
    "magenta": JOURNAL_COLORS[3],
}

DEFAULT_COLORS = JOURNAL_COLORS

GRID_STYLE = {
    "color": "#D0D0D0",
    "linestyle": "--",
    "linewidth": 0.9,
    "alpha": 0.65,
}


@dataclass(frozen=True)
class FigureStyle:
    """Core style controls shared by all competition figures."""

    font_size: float = 15.0
    axes_linewidth: float = 1.8
    line_width: float = 2.8
    marker_size: float = 6.5
    dpi: int = 300


def apply_color_scheme(palette: str | ColorScheme = "journal") -> ColorScheme:
    """Activate a scheme while preserving imported list/dict references."""

    scheme = get_color_scheme(palette)
    JOURNAL_COLORS[:] = scheme.colors
    JOURNAL_PASTELS[:] = scheme.pastels
    DEFAULT_COLORS[:] = scheme.colors
    PALETTE.clear()
    PALETTE.update(
        {
            "blue_main": scheme.colors[0],
            "blue_secondary": scheme.colors[1 % len(scheme.colors)],
            "blue_light": scheme.pastels[0],
            "green_light": scheme.pastels[2 % len(scheme.pastels)],
            "green_mid": scheme.colors[2 % len(scheme.colors)],
            "green_strong": scheme.colors[2 % len(scheme.colors)],
            "red_light": scheme.pastels[1 % len(scheme.pastels)],
            "red_mid": scheme.colors[1 % len(scheme.colors)],
            "red_strong": scheme.colors[1 % len(scheme.colors)],
            "neutral_light": scheme.neutral,
            "neutral": "#8A8A8A",
            "neutral_dark": "#3A3A3A",
            "teal": scheme.colors[2 % len(scheme.colors)],
            "violet": scheme.colors[3 % len(scheme.colors)],
            "gold": scheme.colors[4 % len(scheme.colors)],
            "magenta": scheme.colors[3 % len(scheme.colors)],
        }
    )
    return scheme


def clean_axis(ax: plt.Axes, *, grid: str | None = "y") -> None:
    """Apply restrained grid and tick styling to one axis."""

    ax.tick_params(direction="out", length=5, width=1.2, colors=PALETTE["neutral_dark"])
    if grid:
        ax.grid(axis=grid, **GRID_STYLE, zorder=0)
    ax.set_axisbelow(True)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    """Place a bold panel label at the upper-left corner."""

    text_method = ax.text2D if hasattr(ax, "text2D") else ax.text
    text_method(
        -0.11,
        1.06,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=18,
        fontweight="bold",
        color=PALETTE["neutral_dark"],
    )


def annotate_bars(
    ax: plt.Axes,
    bars: Iterable,
    *,
    fmt: str = "{:.2f}",
    fontsize: float = 11.5,
    padding: float = 3.0,
) -> None:
    """Add compact value labels above a Matplotlib bar container."""

    for bar in bars:
        value = float(bar.get_height())
        ax.annotate(
            fmt.format(value),
            (bar.get_x() + bar.get_width() / 2.0, value),
            xytext=(0, padding),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def grouped_bar(
    ax: plt.Axes,
    categories: Sequence[str],
    series: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    colors: Sequence[str] | None = None,
    hatches: Sequence[str] | None = None,
    annotate: bool = False,
) -> list:
    """Draw a print-safe grouped bar chart and return all containers."""

    values = np.asarray(series, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(categories):
        raise ValueError("series必须是形状为(系列数, 类别数)的二维数据。")
    if values.shape[0] != len(labels):
        raise ValueError("labels数量必须与系列数一致。")
    palette = list(colors or DEFAULT_COLORS)
    patterns = list(hatches or ["", "//", "..", "xx", "\\\\", "oo"])
    x = np.arange(len(categories), dtype=float)
    width = min(0.24, 0.78 / values.shape[0])
    offset_center = (values.shape[0] - 1) / 2.0
    containers = []
    for index, row in enumerate(values):
        bars = ax.bar(
            x + (index - offset_center) * width,
            row,
            width,
            label=labels[index],
            color=palette[index % len(palette)],
            edgecolor="#222222",
            linewidth=1.1,
            hatch=patterns[index % len(patterns)],
            zorder=3,
        )
        containers.append(bars)
        if annotate:
            annotate_bars(ax, bars)
    ax.set_xticks(x, categories)
    clean_axis(ax)
    return containers


def add_demo_note(fig: plt.Figure) -> None:
    """Mark synthetic examples so they cannot be confused with contest results."""

    fig.text(
        0.5,
        -0.018,
        "注：全部数据均为固定随机种子生成的演示数据，仅用于绘图模板验收。",
        ha="center",
        va="top",
        fontsize=11.0,
        color=PALETTE["neutral"],
    )
