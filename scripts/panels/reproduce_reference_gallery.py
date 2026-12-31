"""Reproduce the user-provided reference chart families with synthetic data."""

# Purpose: Provide palette-parameterized, reproducible reference chart implementations.
# Author: fangtoast
# Copyright (c) 2026 fangtoast. Licensed under MIT.

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from PIL import Image, ImageOps
from scipy.stats import gaussian_kde
from sklearn.linear_model import LinearRegression

from mathmodel_plot_style import (
    GRID_STYLE,
    ColorScheme,
    add_demo_note,
    add_panel_label,
    clean_axis,
    get_color_scheme,
    save_figure,
)

SEED = 20260922
FEATURES = [
    "NDBI",
    "NDVI",
    "FAR",
    "Albedo",
    "Dist_Water",
    "BCR",
    "Pop_Density",
    "Green_Ratio",
    "Dist_Center",
    "Water_Ratio",
    "Road_Density",
    "PR",
    "LSI",
    "BH_mean",
    "SVF",
    "LAD",
    "BH_std",
    "FDI",
]


def _cmap(scheme: ColorScheme) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        f"{scheme.name}_diverging",
        [scheme.negative, "#F7F7F7", scheme.positive],
        N=256,
    )


def _note(fig: plt.Figure) -> None:
    add_demo_note(fig)


def _fit_with_ci(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
    model = LinearRegression().fit(x[:, None], y)
    grid = np.linspace(x.min(), x.max(), 180)
    pred = model.predict(grid[:, None])
    residual = y - model.predict(x[:, None])
    spread = np.std(residual, ddof=2)
    centered = np.sum((x - x.mean()) ** 2)
    ci = 1.96 * spread * np.sqrt(1 / x.size + (grid - x.mean()) ** 2 / centered)
    return grid, pred, pred - ci, pred + ci


def _significance(
    ax: plt.Axes, x1: float, x2: float, y: float, text: str = "***"
) -> None:
    ax.plot(
        [x1, x1, x2, x2], [y - 0.05, y, y, y - 0.05], color="#202020", linewidth=1.8
    )
    ax.text((x1 + x2) / 2, y + 0.02, text, ha="center", va="bottom")


def _half_violin(
    ax: plt.Axes,
    values: np.ndarray,
    x: float,
    color: str,
    *,
    width: float = 0.33,
) -> None:
    y = np.linspace(values.min() - 0.12, values.max() + 0.12, 180)
    density = gaussian_kde(values)(y)
    density = density / density.max() * width
    ax.fill_betweenx(y, x, x + density, color=color, alpha=0.28, linewidth=0)
    ax.plot(x + density, y, color=color, linewidth=1.5)
    jitter = np.linspace(-0.11, -0.025, values.size)
    ax.scatter(
        x + jitter,
        values,
        s=23,
        facecolor="white",
        edgecolor=color,
        linewidth=1.0,
        alpha=0.9,
        zorder=3,
    )
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    ax.add_patch(
        plt.Rectangle(
            (x - 0.01, q1),
            0.12,
            q3 - q1,
            facecolor="white",
            edgecolor=color,
            linewidth=1.5,
            zorder=4,
        )
    )
    ax.plot(
        [x - 0.01, x + 0.11], [median, median], color=color, linewidth=1.7, zorder=5
    )


def figure_01_regression_marginals(
    rng: np.random.Generator, output: Path, palette: ColorScheme
) -> list[Path]:
    """Reference image 1: regression, confidence bands, and marginal distributions."""

    fig = plt.figure(figsize=(16, 18), constrained_layout=False)
    outer = fig.add_gridspec(3, 2, hspace=0.22, wspace=0.12)
    palette_pairs = [
        ("regression", (0, 1), (3, 2, 4)),
        ("regression", (2, 1), (2, 1, 0)),
        ("rainbow", (1, 4), (2, 3, 0)),
    ]
    for row, (scheme_name, left_indices, right_indices) in enumerate(palette_pairs):
        scheme = get_color_scheme(scheme_name)
        for col in range(2):
            sub = outer[row, col].subgridspec(
                1, 2, width_ratios=(4.2, 1.15), wspace=0.02
            )
            ax = fig.add_subplot(sub[0, 0])
            marginal = fig.add_subplot(sub[0, 1], sharey=ax)
            count = 2 if col == 0 else 3
            indices = left_indices if col == 0 else right_indices
            markers = ("o", "s", "^")
            labels = ("CR", "PF", "G3")[:count]
            base_x = np.linspace(12, 22.6, 24)
            for series_index in range(count):
                color = scheme.colors[indices[series_index]]
                slope = (-0.075, 0.065, 0.045)[series_index]
                intercept = (2.9, 1.25, 0.9)[series_index]
                x = base_x + rng.normal(0, 0.28, base_x.size)
                y = intercept + slope * x + rng.normal(0, 0.26, x.size)
                grid, pred, lower, upper = _fit_with_ci(x, y)
                ax.scatter(
                    x,
                    y,
                    s=42,
                    marker=markers[series_index],
                    facecolor=scheme.pastels[indices[series_index]],
                    edgecolor=color,
                    linewidth=1.1,
                    alpha=0.92,
                )
                ax.fill_between(grid, lower, upper, color=color, alpha=0.14)
                ax.plot(grid, pred, color=color, linewidth=2.8)
                r2 = LinearRegression().fit(x[:, None], y).score(x[:, None], y)
                ax.text(
                    0.04,
                    0.95 - 0.075 * series_index,
                    f"R² = {r2:.2f}",
                    color=color,
                    transform=ax.transAxes,
                    va="top",
                )
                _half_violin(marginal, y, float(series_index), color)
            ax.set(xlabel="MAT (°C)", ylabel="MIN (mg g⁻¹)", xlim=(11.7, 23.2))
            ax.grid(**GRID_STYLE)
            ax.set_axisbelow(True)
            marginal.set_xlim(-0.28, count - 0.45)
            marginal.set_xticks(np.arange(count), labels)
            marginal.tick_params(axis="y", left=False, labelleft=False)
            marginal.grid(False)
            marginal.spines["left"].set_visible(True)
            marginal.spines["top"].set_visible(True)
            marginal.spines["right"].set_visible(True)
            _significance(marginal, max(0, count - 2), count - 1, 3.75)
    fig.suptitle("回归拟合、置信区间与边缘分布：多配色方案复现")
    fig.subplots_adjust(left=0.06, right=0.985, top=0.94, bottom=0.05)
    _note(fig)
    return save_figure(fig, output / "01_回归拟合与边缘分布_多配色")


def _synthetic_shap(
    rng: np.random.Generator, n: int = 420
) -> tuple[np.ndarray, np.ndarray]:
    values = rng.normal(size=(n, len(FEATURES)))
    scale = np.linspace(1.25, 0.18, len(FEATURES))
    direction = np.where(np.arange(len(FEATURES)) % 3 == 0, -1.0, 1.0)
    shap_values = values * scale * direction + 0.2 * np.sin(values * 2.1)
    return values, shap_values


def _figure_model_validation(
    rng: np.random.Generator, output: Path, palette: ColorScheme
) -> list[Path]:
    observed = rng.normal(44, 4.2, 260)
    predicted = 6.5 + 0.85 * observed + rng.normal(0, 2.0, observed.size)
    train = np.arange(observed.size) < 180
    residual = predicted - observed
    fig = plt.figure(figsize=(9, 10), constrained_layout=True)
    grid = fig.add_gridspec(
        3, 3, height_ratios=(1.1, 4.2, 1.55), width_ratios=(4.2, 1.1, 0.18)
    )
    ax_top = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[1, 0])
    ax_right = fig.add_subplot(grid[1, 1], sharey=ax)
    ax_res = fig.add_subplot(grid[2, 0], sharex=ax)
    ax_top.hist(
        observed, bins=24, density=True, color=palette.pastels[1], edgecolor="white"
    )
    ax_top.set_axis_off()
    ax.scatter(
        observed[train],
        predicted[train],
        color="#AFAFAF",
        s=25,
        alpha=0.65,
        label="Train data",
    )
    ax.scatter(
        observed[~train],
        predicted[~train],
        color=palette.positive,
        s=30,
        alpha=0.75,
        label="Test data",
    )
    line = np.linspace(observed.min() - 1, observed.max() + 1, 120)
    ax.plot(line, line, color="#222222", linestyle="--", label="1:1 line")
    model = LinearRegression().fit(observed[:, None], predicted)
    ax.plot(
        line,
        model.predict(line[:, None]),
        color="#222222",
        linewidth=2.2,
        label="Fitted line",
    )
    ax.set(title="模型性能验证", xlabel="Observed", ylabel="Predicted")
    ax.legend(loc="lower right")
    clean_axis(ax, grid="both")
    ax_right.hist(
        predicted,
        bins=24,
        density=True,
        orientation="horizontal",
        color=palette.pastels[0],
        edgecolor="white",
    )
    ax_right.set_axis_off()
    ax_res.scatter(observed[train], residual[train], color="#AFAFAF", s=20, alpha=0.55)
    ax_res.scatter(
        observed[~train], residual[~train], color=palette.positive, s=25, alpha=0.75
    )
    ax_res.axhline(0, color="#222222", linewidth=1.5)
    ax_res.set(xlabel="Observed", ylabel="Residual")
    clean_axis(ax_res, grid="both")
    _note(fig)
    return save_figure(fig, output / "组件_模型性能验证")


def figure_05_global_shap(
    rng: np.random.Generator, output: Path, palette: ColorScheme
) -> list[Path]:
    values, shap_values = _synthetic_shap(rng)
    importance = np.mean(np.abs(shap_values), axis=0)
    order = np.argsort(importance)[::-1]
    fig, ax = plt.subplots(figsize=(13, 10), constrained_layout=True)
    y_positions = np.arange(len(FEATURES))
    bar_axis = ax.twiny()
    bar_axis.barh(
        y_positions,
        importance[order[::-1]],
        height=0.62,
        color="#CDD8EC",
        zorder=0,
    )
    bar_axis.set_xlim(0, importance.max() * 1.12)
    bar_axis.set_xlabel("Mean Absolute SHAP Value")
    bar_axis.xaxis.set_label_position("top")
    bar_axis.xaxis.tick_top()
    bar_axis.grid(False)
    bar_axis.spines["bottom"].set_visible(False)
    ax.set_zorder(2)
    ax.patch.set_alpha(0)
    color_norm = TwoSlopeNorm(vmin=-3.0, vcenter=0, vmax=3.0)
    for row, feature_index in enumerate(order):
        y = len(FEATURES) - 1 - row
        jitter = rng.normal(0, 0.11, values.shape[0])
        ax.scatter(
            shap_values[:, feature_index],
            y + jitter,
            c=values[:, feature_index],
            cmap=_cmap(palette),
            norm=color_norm,
            s=12,
            alpha=0.72,
            linewidth=0,
            zorder=2,
        )
        ax.text(
            np.quantile(shap_values[:, feature_index], 0.98) + 0.08,
            y,
            f"{importance[feature_index] / importance.sum() * 100:.1f}%",
            va="center",
        )
    ax.axvline(0, color="#777777", linewidth=1.0)
    ax.set_yticks(y_positions, [FEATURES[index] for index in order[::-1]])
    ax.set(
        title="图 2：SHAP 全局特征贡献图", xlabel="SHAP value (impact on model output)"
    )
    clean_axis(ax, grid="x")
    sm = plt.cm.ScalarMappable(norm=color_norm, cmap=_cmap(palette))
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.028)
    cbar.set_label("Feature value")
    cbar.set_ticks([-2, 2], labels=["Low", "High"])
    _note(fig)
    return save_figure(fig, output / "05_SHAP全局特征贡献图")


def _smooth_curve(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    grid = np.linspace(x.min(), x.max(), 160)
    coefficients = np.polyfit(x, y, deg=3)
    return grid, np.polyval(coefficients, grid)


def figure_06_dependence_grid(
    rng: np.random.Generator, output: Path, palette: ColorScheme
) -> list[Path]:
    fig, axes = plt.subplots(4, 3, figsize=(16, 18), constrained_layout=True)
    names = FEATURES[:12]
    for index, (ax, name) in enumerate(zip(axes.ravel(), names, strict=True)):
        x = np.sort(rng.uniform(0.05, 1.0, 230))
        mode = index % 5
        if mode == 0:
            y = 2.4 * np.tanh(5 * (x - 0.45))
        elif mode == 1:
            y = 1.9 - 3.5 * x
        elif mode == 2:
            y = -0.8 + 1.7 / (1 + np.exp(-12 * (x - 0.55)))
        elif mode == 3:
            y = 0.8 - 1.7 * x + 0.25 * np.sin(12 * x)
        else:
            y = -1.6 + 3.2 * x - 1.8 * x**2
        y = y + rng.normal(0, 0.18, x.size)
        interaction = rng.normal(size=x.size)
        ax.scatter(
            x,
            y,
            c=interaction,
            cmap=_cmap(palette),
            norm=TwoSlopeNorm(vcenter=0),
            s=14,
            alpha=0.72,
            linewidth=0,
        )
        grid, smooth = _smooth_curve(x, y)
        ax.plot(
            grid, smooth, color=palette.colors[1], linewidth=2.5, label="Smooth curve"
        )
        ax.fill_between(
            grid, smooth - 0.18, smooth + 0.18, color=palette.pastels[1], alpha=0.32
        )
        threshold = np.quantile(x, 0.48)
        ax.axvline(threshold, color=palette.positive, linestyle="--", linewidth=1.2)
        ax.axhline(0, color="#888888", linestyle="--", linewidth=0.9)
        ax.text(
            threshold,
            np.quantile(y, 0.72),
            f"{threshold:.2f}",
            color=palette.positive,
            ha="center",
        )
        ax.set(title=name, xlabel="Feature value", ylabel="SHAP")
        clean_axis(ax, grid="both")
        if index in (0, 1, 2):
            ax.legend(loc="upper left")
    fig.suptitle("图 3：SHAP 单特征依赖图")
    _note(fig)
    return save_figure(fig, output / "06_SHAP单特征依赖图")


def figure_07_main_interaction_bars(
    rng: np.random.Generator, output: Path, palette: ColorScheme
) -> list[Path]:
    names = FEATURES[:18]
    main = np.sort(rng.gamma(1.6, 0.22, len(names)))[::-1]
    interaction = main * rng.uniform(0.38, 0.78, len(names))
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(17, 8), constrained_layout=True)
    width = 0.36
    bars_main = ax.bar(
        x - width / 2,
        main,
        width,
        color=palette.colors[0],
        alpha=0.82,
        label="Main effect (Mean |SHAP|)",
    )
    bars_interaction = ax.bar(
        x + width / 2,
        interaction,
        width,
        color=palette.colors[1],
        alpha=0.78,
        label="Interaction (sum over others)",
    )
    for bars in (bars_main, bars_interaction):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=10,
            )
    ax.set_xticks(x, names, rotation=90)
    ax.set(
        title="图 4：主效应与交互效应对比图\nAll Features: Main vs Interaction",
        ylabel="Magnitude (Mean |SHAP|)",
    )
    ax.legend(loc="upper right")
    clean_axis(ax)
    _note(fig)
    return save_figure(fig, output / "07_主效应与交互效应对比图")


def _interaction_matrix_figure(
    rng: np.random.Generator,
    palette: ColorScheme,
    *,
    title: str,
    include_ridge: bool = False,
) -> plt.Figure:
    names = [
        "EDU",
        "FOD",
        "SHOP",
        "特征",
        "SPORT",
        "PARK",
        "CULT",
        "TRANS",
        "SEN",
        "HLTH",
    ]
    n = 180
    latent = rng.normal(size=(n, 3))
    data = np.column_stack(
        [
            (
                0.65 * latent[:, index % 3]
                + 0.25 * latent[:, (index + 1) % 3]
                + rng.normal(0, 0.55, n)
            )
            for index in range(len(names))
        ]
    )
    corr = np.corrcoef(data, rowvar=False)
    if include_ridge:
        fig = plt.figure(figsize=(17, 12), constrained_layout=False)
        outer = fig.add_gridspec(1, 2, width_ratios=(1.15, 4.4))
        ridge = fig.add_subplot(outer[0, 0])
        matrix_spec = outer[0, 1].subgridspec(
            len(names), len(names), wspace=0.06, hspace=0.06
        )
        for index, name in enumerate(names):
            values = data[:, index]
            y = np.linspace(values.min(), values.max(), 160)
            density = gaussian_kde(values)(y)
            density = density / density.max() * 0.42
            color = LinearSegmentedColormap.from_list(
                "ridge", [palette.colors[0], palette.colors[1]]
            )(index / (len(names) - 1))
            ridge.fill_betweenx(y * 0.18 + index, 0, density, color=color, alpha=0.35)
            ridge.scatter(
                values * 0.05,
                np.full(n, index) + rng.normal(0, 0.055, n),
                s=6,
                color=color,
                alpha=0.65,
            )
        ridge.set_yticks(np.arange(len(names)), names)
        ridge.invert_yaxis()
        ridge.set(xlabel="Residual")
        clean_axis(ridge, grid=None)
        add_panel_label(ridge, "(a)")
    else:
        fig = plt.figure(figsize=(12, 11), constrained_layout=False)
        matrix_spec = fig.add_gridspec(len(names), len(names), wspace=0.06, hspace=0.06)
    cmap = _cmap(palette)
    for row in range(len(names)):
        for col in range(len(names)):
            ax = fig.add_subplot(matrix_spec[row, col])
            if row < col:
                value = corr[row, col]
                ax.set_facecolor(cmap((value + 1) / 2))
                ax.text(
                    0.5,
                    0.58,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=8,
                )
                stars = ""
                ax.text(
                    0.5,
                    0.32,
                    stars,
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=8,
                )
            elif row > col:
                ax.scatter(
                    data[:, col],
                    data[:, row],
                    s=4,
                    color=palette.colors[1],
                    alpha=0.42,
                    linewidth=0,
                )
            else:
                ax.hist(
                    data[:, col],
                    bins=20,
                    density=True,
                    color=palette.pastels[0],
                    edgecolor=palette.colors[0],
                    linewidth=0.5,
                )
            ax.tick_params(labelsize=6, length=1.5, width=0.5)
            if row == len(names) - 1:
                ax.set_xlabel(names[col], rotation=45, fontsize=8)
            else:
                ax.set_xticklabels([])
            if col == 0 and not include_ridge:
                ax.set_ylabel(names[row], fontsize=8)
            else:
                ax.set_yticklabels([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.6)
    fig.suptitle(title)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.92, bottom=0.07)
    _note(fig)
    return fig


def figure_08_interaction_matrix(
    rng: np.random.Generator, output: Path, palette: ColorScheme
) -> list[Path]:
    fig = _interaction_matrix_figure(rng, palette, title="图 5：特征交互效应复合矩阵图")
    return save_figure(
        fig, output / "08_特征交互效应复合矩阵图", formats=("png", "pdf")
    )


def _figure_pair_interactions(
    rng: np.random.Generator, output: Path, palette: ColorScheme
) -> list[Path]:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    pairs = [
        ("NDVI", name)
        for name in ("Pop_Density", "Water_Ratio", "NDBI", "BCR", "FAR", "PR")
    ]
    for index, (ax, (x_name, color_name)) in enumerate(
        zip(axes.ravel(), pairs, strict=True)
    ):
        x = rng.uniform(0.08, 0.82, 300)
        color_values = rng.normal(size=x.size)
        interaction = (x - 0.45) * color_values * (0.32 + index * 0.035) + rng.normal(
            0, 0.045, x.size
        )
        ax.scatter(
            x,
            interaction,
            c=color_values,
            cmap=_cmap(palette),
            norm=TwoSlopeNorm(vcenter=0),
            s=15,
            alpha=0.72,
            linewidth=0,
        )
        for quantile in np.quantile(x, [0.25, 0.5, 0.75]):
            ax.axvline(quantile, color=palette.accent, linestyle="--", linewidth=1.2)
        ax.axhline(0, color="#888888", linestyle="--", linewidth=0.8)
        ax.set(
            title=f"{x_name} × {color_name}",
            xlabel=x_name,
            ylabel="SHAP Interaction Value",
        )
        clean_axis(ax, grid="both")
    fig.suptitle("图 6：SHAP 成对单特征交互散点图")
    _note(fig)
    return save_figure(fig, output / "组件_SHAP成对单特征交互散点图")


def _figure_interaction_network(
    rng: np.random.Generator, output: Path, palette: ColorScheme
) -> list[Path]:
    names = FEATURES[:15]
    graph = nx.complete_graph(names)
    weights = {edge: rng.uniform(0.02, 0.09) for edge in graph.edges}
    nx.set_edge_attributes(graph, weights, "weight")
    position = nx.circular_layout(graph)
    importance = np.linspace(1.0, 0.2, len(names))
    fig, ax = plt.subplots(figsize=(9, 9), constrained_layout=True)
    nx.draw_networkx_edges(
        graph,
        position,
        ax=ax,
        edge_color=palette.positive,
        alpha=0.22,
        width=[0.6 + 14 * weights[edge] for edge in graph.edges],
    )
    nx.draw_networkx_nodes(
        graph,
        position,
        ax=ax,
        node_size=250 + importance * 700,
        node_color=[
            palette.pastels[index % len(palette.pastels)] for index in range(len(names))
        ],
        edgecolors=palette.negative,
        linewidths=1.2,
    )
    nx.draw_networkx_labels(graph, position, ax=ax, font_size=9)
    ax.set_title("图 7：SHAP 特征影响—交互网络图")
    ax.set_axis_off()
    _note(fig)
    return save_figure(fig, output / "组件_SHAP特征交互网络图")


def _figure_shap_heatmap(
    rng: np.random.Generator, output: Path, palette: ColorScheme
) -> list[Path]:
    _, shap_values = _synthetic_shap(rng, n=560)
    order = np.argsort(np.sum(shap_values, axis=1))
    matrix = shap_values[order].T
    fig = plt.figure(figsize=(14, 8), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 8), width_ratios=(12, 1))
    ax_line = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[1, 0])
    ax_bar = fig.add_subplot(grid[1, 1], sharey=ax)
    ax_line.plot(np.mean(matrix, axis=0), color="#222222", linewidth=1.2)
    ax_line.set_axis_off()
    image = ax.imshow(
        matrix,
        aspect="auto",
        cmap=_cmap(palette),
        norm=TwoSlopeNorm(vcenter=0),
        interpolation="nearest",
    )
    ax.set_yticks(np.arange(len(FEATURES)), FEATURES)
    ax.set(xlabel="Instances", title="图 8：SHAP 热力图")
    ax_bar.barh(
        np.arange(len(FEATURES)), np.mean(np.abs(matrix), axis=1), color="#111111"
    )
    ax_bar.set_axis_off()
    fig.colorbar(image, ax=[ax, ax_bar], pad=0.015, fraction=0.025, label="SHAP value")
    _note(fig)
    return save_figure(fig, output / "组件_SHAP热力图")


def _figure_local_waterfalls(
    rng: np.random.Generator, output: Path, palette: ColorScheme
) -> list[Path]:
    fig, axes = plt.subplots(3, 2, figsize=(15, 10), constrained_layout=True)
    for sample_index, ax in enumerate(axes.ravel()):
        contributions = rng.normal(0, 0.5, 10)
        order = np.argsort(np.abs(contributions))[::-1]
        running = 40.0
        for rank, feature_index in enumerate(order):
            value = contributions[feature_index]
            next_value = running + value
            color = palette.positive if value > 0 else palette.negative
            ax.barh(
                0,
                value,
                left=running,
                height=0.42,
                color=color,
                alpha=0.88,
                edgecolor="white",
            )
            ax.text(
                (running + next_value) / 2,
                0,
                FEATURES[feature_index],
                ha="center",
                va="center",
                fontsize=7,
                color="white",
            )
            running = next_value
        ax.axvline(40, color="#555555", linestyle="--", linewidth=1.0)
        ax.set(title=f"样本 {sample_index + 1}：f(x)={running:.2f}", yticks=[])
        clean_axis(ax, grid="x")
    fig.suptitle("图 9：个体样本 SHAP 力图")
    _note(fig)
    return save_figure(fig, output / "组件_个体样本SHAP力图")


def figure_04_pdp_grid(
    rng: np.random.Generator, output: Path, palette: ColorScheme
) -> list[Path]:
    pairs = [
        ("NDBI", "Albedo"),
        ("NDVI", "BCR"),
        ("NDBI", "NDVI"),
        ("NDBI", "Pop_Density"),
        ("NDVI", "Albedo"),
        ("NDVI", "FAR"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(14, 18), constrained_layout=True)
    for index, (ax, (x_name, y_name)) in enumerate(
        zip(axes.ravel(), pairs, strict=True)
    ):
        x = np.linspace(-0.15, 0.75, 70)
        y = np.linspace(0.08, 0.78 if index != 3 else 34000, 70)
        xx, yy = np.meshgrid(x, y)
        y_scaled = (yy - yy.min()) / (yy.max() - yy.min())
        z = (
            43.5
            + 2.2 * np.tanh(5 * (xx - 0.25))
            - 1.7 * np.tanh(5 * (y_scaled - 0.45))
            + 0.35 * np.sin(7 * xx + index)
        )
        filled = ax.contourf(xx, yy, z, levels=20, cmap=_cmap(palette))
        quartiles = np.quantile(z, [0.25, 0.5, 0.75])
        ax.contour(
            xx,
            yy,
            z,
            levels=quartiles,
            colors=(palette.negative, palette.colors[2], palette.positive),
            linestyles=("--", "-", "--"),
            linewidths=1.4,
        )
        max_index = np.unravel_index(np.argmax(z), z.shape)
        min_index = np.unravel_index(np.argmin(z), z.shape)
        ax.scatter(
            xx[max_index],
            yy[max_index],
            marker="*",
            s=100,
            color=palette.accent,
            edgecolor="#222222",
            linewidth=0.8,
            label=f"Max: {z[max_index]:.2f}",
        )
        ax.scatter(
            xx[min_index],
            yy[min_index],
            marker="o",
            s=55,
            color=palette.colors[2],
            edgecolor="white",
            linewidth=0.7,
            label=f"Min: {z[min_index]:.2f}",
        )
        ax.set(xlabel=x_name, ylabel=y_name)
        ax.legend(loc="best", fontsize=9)
        fig.colorbar(filled, ax=ax, pad=0.02, fraction=0.045)
    fig.suptitle("图 10：二维 PDP 部分偏依赖图")
    _note(fig)
    return save_figure(fig, output / "04_二维PDP部分偏依赖图")


def _make_contact_sheet(
    paths: list[Path], target: Path, *, columns: int, cell: tuple[int, int]
) -> Path:
    rows = int(np.ceil(len(paths) / columns))
    canvas = Image.new("RGB", (cell[0] * columns, cell[1] * rows), "white")
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            thumb = ImageOps.contain(
                image.convert("RGB"),
                (cell[0] - 30, cell[1] - 30),
                Image.Resampling.LANCZOS,
            )
        left = index % columns * cell[0] + (cell[0] - thumb.width) // 2
        top = index // columns * cell[1] + (cell[1] - thumb.height) // 2
        canvas.paste(thumb, (left, top))
    canvas.save(target, dpi=(300, 300), optimize=True)
    return target


def _pair_matrix_variant_pair(
    rng: np.random.Generator,
    output: Path,
    stem: str,
    palette_names: tuple[str, str],
) -> list[Path]:
    figures = []
    pngs: list[Path] = []
    for index, palette_name in enumerate(palette_names, start=1):
        scheme = get_color_scheme(palette_name)
        fig = _interaction_matrix_figure(
            rng,
            scheme,
            title=f"残差分布与 Spearman 相关矩阵（{scheme.name}）",
            include_ridge=True,
        )
        saved = save_figure(
            fig, output / f"{stem}_{index}_{scheme.name}", formats=("png", "pdf")
        )
        figures.extend(saved)
        pngs.append(saved[0])
    figures.append(
        _make_contact_sheet(
            pngs,
            output / f"{stem}.png",
            columns=1,
            cell=(1800, 1350),
        )
    )
    return figures


def _raincloud_axis(
    ax: plt.Axes,
    rng: np.random.Generator,
    palette: ColorScheme,
) -> None:
    groups = [
        rng.normal(8.2, 2.3, 70),
        rng.normal(16.5, 3.4, 70),
        rng.normal(12.8, 2.6, 70),
        rng.normal(15.1, 2.8, 70),
        rng.normal(10.8, 3.1, 70),
    ]
    markers = ("o", "s", "^", "D", "v")
    labels = ("CR", "PF", "G3", "组4", "G5")
    for index, values in enumerate(groups):
        color = palette.colors[index % len(palette.colors)]
        x = float(index)
        jitter = rng.normal(-0.17, 0.035, values.size)
        ax.scatter(
            x + jitter,
            values,
            s=28,
            facecolor="none",
            edgecolor=color,
            marker=markers[index],
            linewidth=1.1,
            alpha=0.88,
        )
        y = np.linspace(max(1, values.min() - 1), values.max() + 1, 180)
        density = gaussian_kde(values)(y)
        density = density / density.max() * 0.32
        ax.fill_betweenx(
            y,
            x + 0.12,
            x + 0.12 + density,
            color=palette.pastels[index % len(palette.pastels)],
            alpha=0.6,
        )
        ax.plot(x + 0.12 + density, y, color=color, linewidth=1.3, alpha=0.75)
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        ax.add_patch(
            plt.Rectangle(
                (x - 0.02, q1),
                0.13,
                q3 - q1,
                facecolor="white",
                edgecolor=color,
                linewidth=1.6,
                zorder=4,
            )
        )
        ax.plot(
            [x - 0.02, x + 0.11], [median, median], color=color, linewidth=1.7, zorder=5
        )
        ax.plot([x + 0.045, x + 0.045], [values.min(), q1], color=color, linewidth=1.2)
        ax.plot([x + 0.045, x + 0.045], [q3, values.max()], color=color, linewidth=1.2)
    ax.set_xticks(np.arange(5), labels)
    ax.set(xlabel="Groups", ylabel="Values", ylim=(1, 31.5))
    _significance(ax, 0, 1, 26.7)
    _significance(ax, 1, 2, 28.5)
    clean_axis(ax)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)


def figure_12_raincloud_palette_grid(
    rng: np.random.Generator, output: Path
) -> list[Path]:
    names = ("blue_rose", "journal", "rainbow", "regression", "blue_gold", "teal_rose")
    fig, axes = plt.subplots(3, 2, figsize=(16, 18), constrained_layout=True)
    for ax, name in zip(axes.ravel(), names, strict=True):
        _raincloud_axis(ax, rng, get_color_scheme(name))
        ax.set_title(f"palette = {name}")
    fig.suptitle("半小提琴—箱线—原始散点组合图：六种统一配色")
    _note(fig)
    return save_figure(fig, output / "12_雨云图_六种配色")


def figure_13_raincloud_single(
    rng: np.random.Generator, output: Path, palette: ColorScheme
) -> list[Path]:
    fig, ax = plt.subplots(figsize=(12, 9), constrained_layout=True)
    _raincloud_axis(ax, rng, palette)
    ax.set_title(f"雨云图单图复现（palette={palette.name}）")
    _note(fig)
    return save_figure(fig, output / "13_雨云图_单图")
