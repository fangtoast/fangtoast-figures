"""Generate a deterministic gallery of common mathematical-modeling figures."""

# Purpose: Exercise the local frozen plotting stack with representative contest charts.
# Author: fangtoast
# Copyright (c) 2026 fangtoast. Licensed under MIT.

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from mathmodel_plot_style import (
    DEFAULT_COLORS,
    DIVERGING_CMAP,
    GRID_STYLE,
    JOURNAL_COLORS,
    JOURNAL_PASTELS,
    PALETTE,
    SEQUENTIAL_CMAP,
    add_demo_note,
    add_panel_label,
    clean_axis,
    grouped_bar,
    save_figure,
)
from matplotlib.colors import TwoSlopeNorm
from scipy.integrate import solve_ivp
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.linear_model import LinearRegression
from sklearn.metrics import ConfusionMatrixDisplay, auc, confusion_matrix, roc_curve

SEED = 20260921
CN_CMAP = DIVERGING_CMAP


def _title(fig: plt.Figure, text: str) -> None:
    fig.suptitle(text, fontsize=22, color=PALETTE["neutral_dark"])
    add_demo_note(fig)


def figure_exploration(rng: np.random.Generator, output: Path) -> list[Path]:
    fig, axes = plt.subplots(2, 2, figsize=(17.0, 12.0), constrained_layout=True)
    days = np.arange(1, 73)
    signal = 42 + 0.35 * days + 6 * np.sin(days / 5.5) + rng.normal(0, 1.8, days.size)
    split = 60
    forecast = 42 + 0.35 * days[split:] + 6 * np.sin(days[split:] / 5.5)
    axes[0, 0].plot(
        days[:split], signal[:split], color=PALETTE["blue_main"], label="历史观测"
    )
    axes[0, 0].plot(
        days[split:],
        forecast,
        color=PALETTE["red_strong"],
        linestyle="--",
        label="预测均值",
    )
    axes[0, 0].fill_between(
        days[split:],
        forecast - 3.5,
        forecast + 3.5,
        color=PALETTE["red_light"],
        alpha=0.75,
        label="95%区间",
    )
    axes[0, 0].axvline(
        split + 0.5, color=PALETTE["neutral"], linewidth=1.8, linestyle=":"
    )
    axes[0, 0].set(title="时间序列与区间预测", xlabel="时间 / 天", ylabel="需求量")
    axes[0, 0].legend(ncol=2, loc="upper left")
    clean_axis(axes[0, 0])

    groups = [
        rng.normal(center, scale, 70)
        for center, scale in [(58, 8), (66, 7), (74, 6), (69, 9)]
    ]
    boxes = axes[0, 1].boxplot(
        groups,
        patch_artist=True,
        tick_labels=["区域A", "区域B", "区域C", "区域D"],
        widths=0.55,
    )
    for patch, color in zip(boxes["boxes"], DEFAULT_COLORS, strict=False):
        patch.set(facecolor=color, alpha=0.70, edgecolor="#222222")
    for median in boxes["medians"]:
        median.set(color="#111111", linewidth=2.4)
    axes[0, 1].set(title="分组分布与异常值", ylabel="指标值")
    clean_axis(axes[0, 1])

    x = rng.uniform(0, 100, 150)
    y = 18 + 0.72 * x + rng.normal(0, 8, x.size)
    model = LinearRegression().fit(x[:, None], y)
    grid = np.linspace(0, 100, 200)
    axes[1, 0].scatter(
        x,
        y,
        s=32,
        alpha=0.62,
        color=PALETTE["teal"],
        edgecolor="white",
        linewidth=0.6,
        label="样本",
    )
    axes[1, 0].plot(
        grid,
        model.predict(grid[:, None]),
        color=PALETTE["red_strong"],
        label="线性拟合",
    )
    axes[1, 0].text(
        0.04,
        0.94,
        f"R² = {model.score(x[:, None], y):.3f}",
        transform=axes[1, 0].transAxes,
        va="top",
    )
    axes[1, 0].set(title="相关关系与回归拟合", xlabel="解释变量 x", ylabel="响应变量 y")
    axes[1, 0].legend(loc="lower right")
    clean_axis(axes[1, 0])

    base = rng.normal(size=(240, 5))
    base[:, 1] = 0.75 * base[:, 0] + 0.45 * rng.normal(size=240)
    base[:, 3] = -0.62 * base[:, 2] + 0.55 * rng.normal(size=240)
    corr = np.corrcoef(base, rowvar=False)
    image = axes[1, 1].imshow(corr, cmap=CN_CMAP, vmin=-1, vmax=1)
    labels = ["人口", "需求", "成本", "效率", "环境"]
    axes[1, 1].set_xticks(range(5), labels, rotation=30, ha="right")
    axes[1, 1].set_yticks(range(5), labels)
    for row in range(5):
        for col in range(5):
            axes[1, 1].text(
                col,
                row,
                f"{corr[row, col]:.2f}",
                ha="center",
                va="center",
                fontsize=11.5,
                color="white" if abs(corr[row, col]) > 0.55 else "#222222",
            )
    fig.colorbar(image, ax=axes[1, 1], shrink=0.82, label="Pearson相关系数")
    axes[1, 1].set_title("指标相关性热力图")
    for label, ax in zip("ABCD", axes.flat, strict=True):
        add_panel_label(ax, label)
    _title(fig, "数学建模常用图（一）：数据探索与统计关系")
    return save_figure(fig, output / "01_数据探索与统计关系")


def figure_validation(rng: np.random.Generator, output: Path) -> list[Path]:
    fig, axes = plt.subplots(2, 2, figsize=(17.0, 12.0), constrained_layout=True)
    observed = np.linspace(15, 105, 130) + rng.normal(0, 4, 130)
    predicted = observed * 0.96 + 3.8 + rng.normal(0, 5.2, 130)
    residual = observed - predicted
    bounds = [
        min(observed.min(), predicted.min()),
        max(observed.max(), predicted.max()),
    ]
    axes[0, 0].scatter(
        observed,
        predicted,
        color=PALETTE["blue_secondary"],
        alpha=0.70,
        s=38,
        edgecolor="white",
        linewidth=0.6,
    )
    axes[0, 0].plot(
        bounds,
        bounds,
        linestyle="--",
        color=PALETTE["red_strong"],
        label="理想线 y = x",
    )
    axes[0, 0].set(title="预测值—观测值一致性", xlabel="观测值", ylabel="预测值")
    axes[0, 0].legend(loc="upper left")
    clean_axis(axes[0, 0], grid="both")

    axes[0, 1].scatter(
        predicted,
        residual,
        color=PALETTE["teal"],
        alpha=0.68,
        s=36,
        edgecolor="white",
        linewidth=0.6,
    )
    axes[0, 1].axhline(0, color=PALETTE["red_strong"], linestyle="--")
    axes[0, 1].fill_between(
        bounds, -10, 10, color=PALETTE["green_light"], alpha=0.65, label="允许误差带"
    )
    axes[0, 1].set(title="残差诊断", xlabel="预测值", ylabel="残差（观测−预测）")
    axes[0, 1].legend(loc="upper right")
    clean_axis(axes[0, 1])

    labels = rng.integers(0, 2, 240)
    logits = (labels * 1.6 - 0.8) + rng.normal(0, 0.9, labels.size)
    scores = 1 / (1 + np.exp(-logits))
    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    axes[1, 0].plot(
        fpr, tpr, color=PALETTE["blue_main"], label=f"ROC（AUC={roc_auc:.3f}）"
    )
    axes[1, 0].plot(
        [0, 1], [0, 1], color=PALETTE["neutral"], linestyle="--", label="随机分类"
    )
    axes[1, 0].fill_between(fpr, tpr, fpr, color=PALETTE["green_light"], alpha=0.5)
    axes[1, 0].set(
        title="分类模型ROC曲线",
        xlabel="假阳性率",
        ylabel="真阳性率",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axes[1, 0].legend(loc="lower right")
    clean_axis(axes[1, 0], grid="both")

    predictions = (scores >= 0.5).astype(int)
    matrix = confusion_matrix(labels, predictions)
    display = ConfusionMatrixDisplay(matrix, display_labels=["负类", "正类"])
    display.plot(ax=axes[1, 1], cmap=SEQUENTIAL_CMAP, colorbar=False, values_format="d")
    axes[1, 1].set(title="混淆矩阵", xlabel="预测类别", ylabel="真实类别")
    for label, ax in zip("ABCD", axes.flat, strict=True):
        add_panel_label(ax, label)
    _title(fig, "数学建模常用图（二）：模型拟合与预测验证")
    return save_figure(fig, output / "02_模型拟合与预测验证")


def _pareto_mask(points: np.ndarray) -> np.ndarray:
    mask = np.ones(points.shape[0], dtype=bool)
    for index, point in enumerate(points):
        dominates = np.all(points <= point, axis=1) & np.any(points < point, axis=1)
        if np.any(dominates):
            mask[index] = False
    return mask


def figure_decision(
    rng: np.random.Generator, output: Path
) -> tuple[list[Path], np.ndarray, np.ndarray]:
    fig, axes = plt.subplots(2, 2, figsize=(17.0, 12.0), constrained_layout=True)
    iterations = np.arange(1, 121)
    best = (
        52
        + 75 * np.exp(-iterations / 24)
        + 0.8 * np.exp(-iterations / 45) * np.sin(iterations / 2.8)
    )
    average = best + 8 + 14 * np.exp(-iterations / 30)
    axes[0, 0].plot(
        iterations, average, color=PALETTE["neutral"], label="种群平均目标值"
    )
    axes[0, 0].plot(
        iterations, best, color=PALETTE["blue_main"], label="当前最优目标值"
    )
    axes[0, 0].set(title="启发式算法收敛过程", xlabel="迭代次数", ylabel="目标函数值")
    axes[0, 0].legend()
    clean_axis(axes[0, 0])

    points = np.column_stack([rng.uniform(18, 88, 130), rng.uniform(8, 72, 130)])
    points[:, 1] += 52 * np.exp(-(points[:, 0] - 18) / 28)
    mask = _pareto_mask(points)
    axes[0, 1].scatter(
        points[~mask, 0],
        points[~mask, 1],
        color=PALETTE["neutral_light"],
        edgecolor=PALETTE["neutral"],
        s=30,
        label="可行解",
    )
    front = points[mask][np.argsort(points[mask, 0])]
    axes[0, 1].plot(
        front[:, 0],
        front[:, 1],
        color=PALETTE["red_strong"],
        marker="o",
        label="Pareto前沿",
    )
    axes[0, 1].set(
        title="双目标优化Pareto前沿",
        xlabel="成本（越小越好）",
        ylabel="风险（越小越好）",
    )
    axes[0, 1].legend()
    clean_axis(axes[0, 1], grid="both")

    factors = np.array(
        ["需求增长率", "单位成本", "服务能力", "故障概率", "折现率", "运输时间"]
    )
    effects = np.array([18.2, -14.8, 11.4, -9.6, 6.2, -4.7])
    order = np.argsort(np.abs(effects))
    colors = [
        DIVERGING_CMAP(0.86) if value >= 0 else DIVERGING_CMAP(0.14)
        for value in effects[order]
    ]
    axes[1, 0].barh(
        factors[order], effects[order], color=colors, edgecolor="#222222", linewidth=1.1
    )
    axes[1, 0].axvline(0, color="#222222", linewidth=1.8)
    axes[1, 0].set(
        title="敏感性分析（龙卷风图）", xlabel="参数变化10%引起的目标变化 / %"
    )
    clean_axis(axes[1, 0], grid="x")

    categories = ["预测精度", "稳定性", "可解释性"]
    containers = grouped_bar(
        axes[1, 1],
        categories,
        [[0.91, 0.88, 0.82], [0.87, 0.92, 0.90], [0.83, 0.80, 0.95]],
        ["模型A", "模型B", "模型C"],
        colors=[PALETTE["blue_main"], PALETTE["green_strong"], PALETTE["red_mid"]],
        hatches=["", "//", ".."],
    )
    axes[1, 1].set(title="多指标模型比较", ylabel="标准化得分", ylim=(0.72, 1.0))
    axes[1, 1].legend(ncol=3, loc="upper center")
    for bars in containers:
        for bar in bars:
            axes[1, 1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.006,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=11.5,
            )
    for label, ax in zip("ABCD", axes.flat, strict=True):
        add_panel_label(ax, label)
    _title(fig, "数学建模常用图（三）：优化、敏感性与决策比较")
    return save_figure(fig, output / "03_优化敏感性与决策比较"), points, mask


def figure_structure(rng: np.random.Generator, output: Path) -> list[Path]:
    fig = plt.figure(figsize=(17.0, 12.0), constrained_layout=True)
    axes = [
        fig.add_subplot(2, 2, 1),
        fig.add_subplot(2, 2, 2),
        fig.add_subplot(2, 2, 3, projection="3d"),
        fig.add_subplot(2, 2, 4),
    ]
    samples, _ = make_blobs(
        n_samples=240,
        centers=4,
        cluster_std=[0.72, 0.92, 0.65, 0.82],
        random_state=SEED,
    )
    kmeans = KMeans(n_clusters=4, random_state=SEED, n_init=20).fit(samples)
    for cluster in range(4):
        subset = samples[kmeans.labels_ == cluster]
        axes[0].scatter(
            subset[:, 0],
            subset[:, 1],
            s=28,
            alpha=0.68,
            color=DEFAULT_COLORS[cluster],
            label=f"簇{cluster + 1}",
        )
    axes[0].scatter(
        kmeans.cluster_centers_[:, 0],
        kmeans.cluster_centers_[:, 1],
        marker="X",
        s=140,
        color="#111111",
        edgecolor="white",
        linewidth=1.2,
        label="聚类中心",
    )
    axes[0].set(title="K-means聚类结果", xlabel="主特征1", ylabel="主特征2")
    axes[0].legend(ncol=2, loc="best")
    clean_axis(axes[0], grid="both")

    graph = nx.Graph()
    edges = [
        ("A", "B", 4),
        ("A", "C", 2),
        ("B", "C", 1),
        ("B", "D", 5),
        ("C", "D", 8),
        ("C", "E", 10),
        ("D", "E", 2),
        ("D", "F", 6),
        ("E", "F", 3),
    ]
    graph.add_weighted_edges_from(edges)
    path = nx.shortest_path(graph, "A", "F", weight="weight")
    forward_edges = set(pairwise(path))
    path_edges = forward_edges | {(end, start) for start, end in forward_edges}
    positions = nx.spring_layout(graph, seed=SEED)
    nx.draw_networkx_nodes(
        graph,
        positions,
        ax=axes[1],
        node_color=PALETTE["green_light"],
        edgecolors=PALETTE["blue_main"],
        node_size=900,
        linewidths=2.0,
    )
    nx.draw_networkx_labels(
        graph, positions, ax=axes[1], font_size=15, font_family="Times New Roman"
    )
    normal = [(u, v) for u, v in graph.edges if (u, v) not in path_edges]
    selected = [(u, v) for u, v in graph.edges if (u, v) in path_edges]
    nx.draw_networkx_edges(
        graph,
        positions,
        edgelist=normal,
        ax=axes[1],
        edge_color=PALETTE["neutral"],
        width=2.0,
    )
    nx.draw_networkx_edges(
        graph,
        positions,
        edgelist=selected,
        ax=axes[1],
        edge_color=PALETTE["red_strong"],
        width=4.0,
    )
    nx.draw_networkx_edge_labels(
        graph,
        positions,
        edge_labels=nx.get_edge_attributes(graph, "weight"),
        ax=axes[1],
        font_size=13,
        font_family="Times New Roman",
    )
    axes[1].set_title(f"加权网络最短路：{'→'.join(path)}")
    axes[1].set_axis_off()

    x = np.linspace(-2.5, 2.5, 80)
    y = np.linspace(-2.5, 2.5, 80)
    xx, yy = np.meshgrid(x, y)
    zz = (
        np.sin(np.sqrt(xx**2 + yy**2) * 2.2) * np.exp(-0.22 * (xx**2 + yy**2))
        + 0.12 * xx
    )
    surface = axes[2].plot_surface(
        xx,
        yy,
        zz,
        cmap=DIVERGING_CMAP,
        norm=TwoSlopeNorm(vmin=float(zz.min()), vcenter=0.0, vmax=float(zz.max())),
        linewidth=0,
        antialiased=True,
        alpha=0.93,
    )
    axes[2].set(title="响应面与参数交互", xlabel="x₁", ylabel="x₂")
    colorbar = fig.colorbar(surface, ax=axes[2], shrink=0.62, pad=0.10)
    colorbar.set_label("目标值", fontsize=15, labelpad=10)
    axes[2].view_init(elev=27, azim=-55)

    def sir(_time: float, state: np.ndarray) -> list[float]:
        susceptible, infected, _recovered = state
        infection = 0.42 * susceptible * infected
        recovery = 0.12 * infected
        return [-infection, infection - recovery, recovery]

    solution = solve_ivp(
        sir,
        (0, 80),
        [0.985, 0.015, 0.0],
        t_eval=np.linspace(0, 80, 320),
        rtol=1e-9,
        atol=1e-12,
    )
    axes[3].plot(solution.t, solution.y[0], color=PALETTE["blue_main"], label="易感 S")
    axes[3].plot(solution.t, solution.y[1], color=PALETTE["red_strong"], label="感染 I")
    axes[3].plot(
        solution.t, solution.y[2], color=PALETTE["green_strong"], label="恢复 R"
    )
    axes[3].set(
        title="常微分方程动力学轨迹",
        xlabel="时间 / 天",
        ylabel="人群比例",
        ylim=(0, 1.02),
    )
    axes[3].legend(ncol=3)
    clean_axis(axes[3])
    for label, ax in zip("ABCD", axes, strict=True):
        add_panel_label(ax, label)
    _title(fig, "数学建模常用图（四）：聚类、网络、响应面与动力学")
    return save_figure(fig, output / "04_结构空间与动力学模型")


def figure_publication_extensions(rng: np.random.Generator, output: Path) -> list[Path]:
    """Add common journal-style statistical and multivariate plot patterns."""

    fig = plt.figure(figsize=(17.0, 12.0), constrained_layout=True)
    layout = fig.add_gridspec(2, 2)
    axes = [
        fig.add_subplot(layout[0, 0]),
        fig.add_subplot(layout[0, 1]),
        fig.add_subplot(layout[1, 0]),
        fig.add_subplot(layout[1, 1], projection="polar"),
    ]

    categories = np.array(["情景1", "情景2", "情景3", "情景4"])
    base_means = np.array(
        [[58, 66, 72, 78], [64, 72, 80, 86], [69, 77, 84, 91]], dtype=float
    )
    replicate_values = base_means[:, :, None] + rng.normal(0, 3.2, (3, 4, 6))
    x_positions = np.arange(categories.size, dtype=float)
    width = 0.22
    for series_index, label in enumerate(["基准方案", "改进方案", "优化方案"]):
        means = replicate_values[series_index].mean(axis=1)
        sem = replicate_values[series_index].std(axis=1, ddof=1) / np.sqrt(6)
        positions = x_positions + (series_index - 1) * width
        axes[0].bar(
            positions,
            means,
            width,
            yerr=sem,
            capsize=5,
            label=label,
            color=JOURNAL_PASTELS[series_index * 2],
            edgecolor=JOURNAL_COLORS[series_index * 2],
            linewidth=1.5,
            error_kw={"elinewidth": 1.6, "capthick": 1.6},
            zorder=3,
        )
        for category_index, position in enumerate(positions):
            jitter = np.linspace(-0.045, 0.045, 6)
            axes[0].scatter(
                position + jitter,
                replicate_values[series_index, category_index],
                s=30,
                facecolor="white",
                edgecolor=JOURNAL_COLORS[series_index * 2],
                linewidth=1.0,
                zorder=4,
            )
    axes[0].set(
        title="均值、标准误与原始散点（每组 n = 6）",
        ylabel="综合得分",
        ylim=(45, 104),
    )
    axes[0].set_xticks(x_positions, categories)
    axes[0].legend(ncol=3, loc="upper left")
    clean_axis(axes[0])

    regression_x = rng.uniform(5, 95, 135)
    regression_y = 24 + 0.63 * regression_x + rng.normal(0, 7.0, regression_x.size)
    regression_model = LinearRegression().fit(regression_x[:, None], regression_y)
    regression_grid = np.linspace(5, 95, 240)
    prediction = regression_model.predict(regression_grid[:, None])
    residual_std = np.std(
        regression_y - regression_model.predict(regression_x[:, None]), ddof=2
    )
    centered_sum = np.sum((regression_x - regression_x.mean()) ** 2)
    confidence = (
        1.96
        * residual_std
        * np.sqrt(
            1 / regression_x.size
            + (regression_grid - regression_x.mean()) ** 2 / centered_sum
        )
    )
    axes[1].scatter(
        regression_x,
        regression_y,
        s=42,
        color=JOURNAL_PASTELS[2],
        edgecolor=JOURNAL_COLORS[2],
        linewidth=0.8,
        alpha=0.78,
        label="样本",
    )
    axes[1].fill_between(
        regression_grid,
        prediction - confidence,
        prediction + confidence,
        color=JOURNAL_PASTELS[1],
        alpha=0.58,
        label="95%置信带",
    )
    axes[1].plot(
        regression_grid,
        prediction,
        color=JOURNAL_COLORS[1],
        linewidth=3.4,
        label="回归趋势",
    )
    axes[1].text(
        0.05,
        0.92,
        f"R² = {regression_model.score(regression_x[:, None], regression_y):.3f}",
        transform=axes[1].transAxes,
        va="top",
    )
    axes[1].set(title="散点回归与置信带", xlabel="解释变量", ylabel="响应变量")
    axes[1].legend(loc="lower right")
    clean_axis(axes[1], grid="both")

    months = np.arange(1, 13)
    seasonal_center = 42 + 20 * np.sin((months - 3) * np.pi / 6)
    trajectories = seasonal_center + rng.normal(0, 7.5, (20, months.size))
    for trajectory in trajectories:
        axes[2].plot(
            months,
            trajectory,
            color=JOURNAL_PASTELS[4],
            linewidth=1.2,
            alpha=0.48,
        )
    lower, mean, upper = (
        np.quantile(trajectories, 0.25, axis=0),
        trajectories.mean(axis=0),
        np.quantile(trajectories, 0.75, axis=0),
    )
    axes[2].fill_between(
        months,
        lower,
        upper,
        color=JOURNAL_PASTELS[5],
        alpha=0.42,
        label="四分位区间",
    )
    axes[2].plot(
        months,
        mean,
        color=JOURNAL_COLORS[5],
        linewidth=3.6,
        marker="o",
        label="总体均值",
    )
    axes[2].set(
        title="多轨迹与总体趋势",
        xlabel="月份",
        ylabel="月度指标",
        xticks=months,
    )
    axes[2].legend(ncol=2, loc="upper right")
    clean_axis(axes[2], grid="both")

    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    closed_angles = np.r_[angles, angles[0]]
    polar_values = np.array(
        [
            62 + 14 * np.sin(angles + 0.4),
            58 + 16 * np.sin(angles - 0.8),
            66 + 12 * np.cos(angles + 0.3),
        ]
    )
    for values, color, label in zip(
        polar_values,
        [JOURNAL_COLORS[0], JOURNAL_COLORS[1], JOURNAL_COLORS[2]],
        ["方案A", "方案B", "方案C"],
        strict=True,
    ):
        closed_values = np.r_[values, values[0]]
        axes[3].plot(
            closed_angles, closed_values, color=color, linewidth=3.0, label=label
        )
        axes[3].fill(closed_angles, closed_values, color=color, alpha=0.16)
        axes[3].scatter(
            angles,
            values,
            s=42,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=4,
        )
    axes[3].set_theta_offset(np.pi / 2)
    axes[3].set_theta_direction(-1)
    axes[3].set_xticks(angles, [f"指标{i}" for i in range(1, 13)])
    axes[3].set_ylim(0, 90)
    axes[3].set_yticks([30, 60, 90])
    axes[3].grid(**GRID_STYLE)
    axes[3].spines["polar"].set_linewidth(1.8)
    axes[3].set_title("环形多指标比较", pad=22)
    axes[3].legend(loc="upper right", bbox_to_anchor=(1.18, 1.14))

    for label, ax in zip("ABCD", axes, strict=True):
        add_panel_label(ax, label)
    _title(fig, "数学建模常用图（五）：统计检验、回归、多轨迹与环形比较")
    return save_figure(fig, output / "06_论文常用统计与多变量图")
