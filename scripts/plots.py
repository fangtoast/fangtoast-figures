"""Figure plot implementations and registration.

Author: fangtoast
Copyright (c) 2026 fangtoast. Licensed under MIT.
"""

import warnings
import numpy as np
from scipy.stats import gaussian_kde
from matplotlib.colors import LinearSegmentedColormap
from theme import INK


def unique(rows, key):
    return list(dict.fromkeys(row[key] for row in rows))


def require_colors(labels, colors):
    if len(labels) > len(colors):
        raise ValueError(
            f"当前配色只有 {len(colors)} 个类别色，但数据包含 {len(labels)} 类；请选择更长的配色或减少类别数"
        )


def num(row, key):
    value = float(row[key])
    if not np.isfinite(value):
        raise ValueError(f"{key} 必须是有限数值")
    return value


def distribution(ax, rows, colors, kind):
    rng = np.random.default_rng(20261015)
    labels = unique(rows, "group")
    require_colors(labels, colors)
    for i, label in enumerate(labels):
        vals = np.array([num(r, "value") for r in rows if r["group"] == label])
        if len(vals) < 2:
            raise ValueError("分布图每组至少需要两个观测值")
        color = colors[i]
        if kind in ("raincloud", "violin") and np.ptp(vals) > 0:
            if kind == "raincloud":
                grid = np.linspace(vals.min(), vals.max(), 200)
                density = gaussian_kde(vals)(grid)
                density = density / density.max() * 0.33
                ax.fill_betweenx(
                    grid,
                    i + 0.12,
                    i + 0.12 + density,
                    facecolor=color,
                    edgecolor=color,
                    alpha=0.27,
                )
            else:
                parts = ax.violinplot(
                    [vals], positions=[i], widths=0.75, showextrema=False
                )
                for body in parts["bodies"]:
                    body.set_facecolor(color)
                    body.set_edgecolor(color)
                    body.set_alpha(0.23)
        elif kind in ("raincloud", "violin"):
            warnings.warn(f"{label} 的数值相同，省略密度估计，仅显示样本与箱线")
        ax.boxplot(
            [vals],
            positions=[i],
            widths=0.13 if kind != "box" else 0.45,
            patch_artist=True,
            showfliers=False,
            boxprops={"facecolor": "white", "edgecolor": color, "linewidth": 1.3},
            whiskerprops={"color": color},
            capprops={"color": color},
            medianprops={"color": color, "linewidth": 1.5},
        )
        offset = -0.25 if kind == "raincloud" else 0
        jitter = 0.05 if kind == "raincloud" else 0.12
        ax.scatter(
            i + offset + rng.uniform(-jitter, jitter, len(vals)),
            vals,
            s=16,
            color=color,
            alpha=0.6,
            edgecolors="white",
            linewidths=0.3,
            zorder=3,
        )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.6, len(labels) - 0.35)


def grid_values(rows, key1, key2, value):
    left, right = unique(rows, key1), unique(rows, key2)
    lookup = {}
    for r in rows:
        key = (r[key1], r[key2])
        if key in lookup:
            raise ValueError(f"重复组合：{key}；请先明确聚合方式")
        lookup[key] = r
    expected = {(a, b) for a in left for b in right}
    if set(lookup) != expected:
        raise ValueError("分类矩阵不完整；缺失值不能当作零")
    values = np.array([[num(lookup[a, b], value) for b in right] for a in left])
    return left, right, values, lookup


def bars(ax, rows, colors, kind, config=None):
    config = config or {}
    categories, series, vals, lookup = grid_values(rows, "category", "series", "value")
    require_colors(series, colors)
    x = np.arange(len(categories))
    width = 0.79 / len(series)
    if kind == "stacked":
        if (vals < 0).any() or not np.allclose(
            vals.sum(axis=1), 100, atol=0.05, rtol=0
        ):
            raise ValueError("百分比堆叠图要求非负数，且每类之和为 100（容差 0.05）")
    bottom = np.zeros(len(categories))
    for j, name in enumerate(series):
        color = colors[j]
        if kind == "bar":
            sd = np.array([num(lookup[c, name], "sd") for c in categories])
            if (sd < 0).any():
                raise ValueError("标准差不能为负数")
            pos = x + (j - (len(series) - 1) / 2) * width
            container = ax.bar(
                pos,
                vals[:, j],
                width * 0.94,
                yerr=sd,
                color=color,
                alpha=0.83,
                edgecolor=color,
                label=name,
                error_kw={
                    "elinewidth": 0.95,
                    "capsize": 2.2,
                    "capthick": 0.95,
                    "ecolor": INK,
                },
            )
            if config.get("show_values", False):
                for rect, value, error in zip(container, vals[:, j], sd):
                    ax.annotate(
                        f"{value:.{int(config.get('value_decimals', 2))}f}",
                        (
                            rect.get_x() + rect.get_width() / 2,
                            value + error if value >= 0 else value - error,
                        ),
                        rotation=90,
                        xytext=(0, 2 if value >= 0 else -2),
                        textcoords="offset points",
                        ha="center",
                        va="bottom" if value >= 0 else "top",
                        fontsize=8,
                    )
            ax.margins(y=0.30 if config.get("show_values") else 0.08)
        else:
            ax.bar(
                x,
                vals[:, j],
                0.65,
                bottom=bottom,
                color=color,
                edgecolor="white",
                label=name,
            )
            for i, v in enumerate(vals[:, j]):
                if v >= 10:
                    ax.text(
                        i,
                        bottom[i] + v / 2,
                        f"{v:.0f}%",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=10,
                    )
            bottom += vals[:, j]
    if (
        kind == "bar"
        and (vals >= 0).all()
        and all(num(r, "value") - num(r, "sd") >= 0 for r in rows)
    ):
        ax.set_ylim(bottom=0)
    ax.set_xticks(x, categories)
    if kind == "stacked":
        ax.set_ylim(0, 100)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=min(len(series), 4))


def lines(ax, rows, colors):
    labels = unique(rows, "series")
    require_colors(labels, colors)
    for j, label in enumerate(labels):
        data = sorted(
            [r for r in rows if r["series"] == label], key=lambda r: num(r, "x")
        )
        x, y, lo, hi = (
            np.array([num(r, k) for r in data]) for k in ("x", "mean", "lower", "upper")
        )
        if len(x) < 2 or len(np.unique(x)) != len(x):
            raise ValueError("每条曲线至少两个点，且 x 不可重复")
        if np.any(lo > y) or np.any(y > hi):
            raise ValueError("区间必须满足 lower <= mean <= upper")
        color = colors[j]
        ax.fill_between(x, lo, hi, color=color, alpha=0.17, linewidth=0)
        ax.plot(x, y, color=color, marker=["o", "s", "^"][j % 3], label=label)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3)


def scatter(ax, rows, colors):
    x, y = (np.array([num(r, k) for r in rows]) for k in ("observed", "predicted"))
    if len(x) < 2 or np.ptp(x) == 0:
        raise ValueError("预测对比要求至少两个观测且观测值有变化")
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    pad = (hi - lo) * 0.05
    ax.scatter(
        x, y, s=22, alpha=0.55, color=colors[0], edgecolors="white", linewidths=0.4
    )
    ax.plot(
        [lo - pad, hi + pad],
        [lo - pad, hi + pad],
        "--",
        color="#555555",
        linewidth=1,
        label="1:1",
    )
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal", adjustable="box")
    r2 = 1 - np.sum((y - x) ** 2) / np.sum((x - x.mean()) ** 2)
    rmse = np.sqrt(np.mean((y - x) ** 2))
    ax.text(
        0.05,
        0.95,
        f"R² = {r2:.3f}\nRMSE = {rmse:.3f}\nn = {len(x)}",
        transform=ax.transAxes,
        va="top",
        fontsize=11,
    )
    ax.legend(loc="lower right")


def heatmap(fig, ax, rows, palette):
    yl, xl, vals, _ = grid_values(rows, "row", "column", "value")
    if (
        yl != xl
        or not np.allclose(vals, vals.T, atol=1e-6)
        or not np.allclose(np.diag(vals), 1)
    ):
        raise ValueError("相关矩阵要求同序行列、对称且对角线为 1")
    if np.any(np.abs(vals) > 1):
        raise ValueError("相关系数必须在 [-1, 1]")
    cmap = LinearSegmentedColormap.from_list("correlation", palette["diverging_colors"])
    im = ax.pcolormesh(
        np.arange(len(xl) + 1) - 0.5,
        np.arange(len(yl) + 1) - 0.5,
        vals,
        vmin=-1,
        vmax=1,
        cmap=cmap,
    )
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xticks(range(len(xl)), xl, rotation=35, ha="right")
    ax.set_yticks(range(len(yl)), yl)
    for i in range(len(yl)):
        for j in range(len(xl)):
            ax.text(
                j,
                i,
                f"{vals[i,j]:.2f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if abs(vals[i, j]) > 0.7 else "#333333",
            )
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04, label="Pearson r")


# Each ID owns its output stem, CSV contract and drawing callback.
# Callbacks share (fig, ax, rows, palette, config) so render need not branch.
def _distribution(kind):
    return lambda fig, ax, rows, palette, config: distribution(
        ax, rows, palette["colors"], kind
    )


def _bars(kind):
    return lambda fig, ax, rows, palette, config: bars(
        ax, rows, palette["colors"], kind, config
    )


PLOTS = {
    "raincloud": ("01_雨云图", ("group", "value"), _distribution("raincloud")),
    "violin": ("02_小提琴图", ("group", "value"), _distribution("violin")),
    "box": ("03_箱线散点图", ("group", "value"), _distribution("box")),
    "bar": ("04_分组柱状图", ("category", "series", "value", "sd"), _bars("bar")),
    "line": (
        "05_折线与区间带",
        ("series", "x", "mean", "lower", "upper"),
        lambda fig, ax, rows, palette, config: lines(ax, rows, palette["colors"]),
    ),
    "scatter": (
        "06_预测对比散点",
        ("observed", "predicted"),
        lambda fig, ax, rows, palette, config: scatter(ax, rows, palette["colors"]),
    ),
    "heatmap": (
        "07_相关热力图",
        ("row", "column", "value"),
        lambda fig, ax, rows, palette, config: heatmap(fig, ax, rows, palette),
    ),
    "stacked": ("08_百分比堆叠柱图", ("category", "series", "value"), _bars("stacked")),
}
TEMPLATES = {key: value[0] for key, value in PLOTS.items()}
FIELDS = {key: value[1] for key, value in PLOTS.items()}
