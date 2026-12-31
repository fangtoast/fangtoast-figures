"""FangToast 绘图样式。"""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.colors import to_hex, to_rgb
from matplotlib.collections import PathCollection

ASSETS = Path(__file__).resolve().parents[1] / "assets"
COLORS = json.loads((ASSETS / "palette.json").read_text(encoding="utf8"))
INK, GRID = COLORS["ink"], COLORS["grid"]
FILL, DEEP = COLORS["fill"], COLORS["line"]
available = {f.name for f in font_manager.fontManager.ttflist}


def first_font(names):
    return next((n for n in names if n in available), None)


CJK = first_font(
    [
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "PingFang SC",
        "SimSun",
    ]
)
FONT = [
    f for f in [first_font(["Comic Sans MS", "Comic Neue"]), CJK, "DejaVu Sans"] if f
]
MARKS = ["s", "o", "^", "D", "v", "P"]
STYLES = ["--", "-", "-.", ":", "--", "-"]


def setup():
    plt.rcParams.update(
        {
            "font.family": FONT,
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.labelweight": "bold",
            "axes.linewidth": 1.35,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "legend.fontsize": 10,
            "legend.fancybox": False,
            "legend.frameon": True,
            "legend.edgecolor": INK,
            "legend.framealpha": 0.96,
            "legend.borderpad": 0.32,
            "legend.labelspacing": 0.26,
            "legend.handlelength": 1.45,
            "legend.handletextpad": 0.45,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
            "mathtext.fontset": "stix",
            "axes.axisbelow": True,
        }
    )


def frame(ax, grid=None, lw=1.35):
    if not ax.axison or ax.name != "rectilinear" or ax.get_label() == "<colorbar>":
        return
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(INK)
        sp.set_linewidth(lw)
    ax.tick_params(direction="in", length=3.4, width=min(lw, 1.1))
    if grid:
        ax.grid(False)
        ax.grid(axis=grid, color=GRID, linestyle="--", linewidth=0.75, alpha=1)
        ax.set_axisbelow(True)
    for lab in [ax.xaxis.label, ax.yaxis.label]:
        lab.set_weight("bold")
    for ln in ax.get_xgridlines() + ax.get_ygridlines():
        ln.set(color=GRID, linestyle="--", linewidth=0.75)


def legend_style(leg):
    leg.set_frame_on(True)
    leg.get_frame().set(
        boxstyle="square,pad=0",
        facecolor="white",
        edgecolor=INK,
        alpha=0.96,
        linewidth=0.95,
    )


def palette(kind, rows):
    key = "series" if kind in ("bar", "line", "stacked") else "group"
    n = len({r.get(key) for r in rows})
    order = [0, 2, 1] if n == 3 and kind in ("bar", "line") else list(range(6))
    meta = {}
    meta["colors"] = [DEEP[i] for i in order]
    meta["diverging_colors"] = [DEEP[0], "#FAFBFD", DEEP[1]]
    return meta


def bar_edge(fill):
    """保持柱体色相，将 RGB 通道值同步降低 18%。"""
    return tuple(c * 0.82 for c in to_rgb(fill))


def finish_single(fig, ax, kind, config):
    frame(
        ax,
        ("both" if kind in ("line", "scatter") else "y")
        if config.get("grid", True)
        else None,
    )
    if kind in ("bar", "stacked"):
        bars = [b for b in ax.containers if hasattr(b, "patches")]
        for j, bc in enumerate(bars):
            k = DEEP.index(to_hex(bc.patches[0].get_facecolor()).upper())
            for p in bc.patches:
                p.set(
                    facecolor=FILL[k],
                    edgecolor=bar_edge(FILL[k]),
                    linewidth=1.15,
                    alpha=1,
                )
            if kind == "bar":
                for t in ax.texts[j * len(bc) : (j + 1) * len(bc)]:
                    featured = k == 1
                    t.set(
                        color=DEEP[k] if featured else INK,
                        weight="bold" if featured else "normal",
                        fontsize=6.9,
                    )
        if kind == "stacked":
            for t in ax.texts:
                t.set(color=INK, weight="bold")
        ax.legend(
            handles=bars,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.015),
            ncol=min(5, len(bars)),
            **(
                dict(
                    fontsize=7.6,
                    handlelength=1.15,
                    columnspacing=0.9,
                    handletextpad=0.35,
                    borderpad=0.28,
                )
                if kind == "bar"
                else {}
            ),
        )
        ax.set_axisbelow(True)
    elif kind == "line":
        for ln in ax.lines:
            k = DEEP.index(to_hex(ln.get_color()).upper())
            ln.set(
                marker=MARKS[k],
                linestyle=STYLES[k],
                markerfacecolor=FILL[k],
                markeredgecolor=DEEP[k],
                markeredgewidth=1.35,
                markersize=6.1,
                linewidth=2.1 if k == 1 else 1.8,
            )
        for ci in ax.collections:
            ci.set_alpha(0.13)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=3)
    elif kind in ("box", "violin", "raincloud"):
        for patch in ax.patches:
            k = DEEP.index(to_hex(patch.get_edgecolor()).upper())
            patch.set(
                facecolor=FILL[k] if kind == "box" else "white",
                edgecolor=INK,
                linewidth=1.05,
            )
        for artist in ax.collections:
            k = DEEP.index(to_hex(artist.get_facecolor()[0]).upper())
            if isinstance(artist, PathCollection):
                artist.set(
                    facecolor=FILL[k],
                    edgecolor=DEEP[k],
                    alpha=0.85,
                    linewidth=0.75,
                    zorder=2.2,
                )
            else:
                artist.set(
                    facecolor=FILL[k], edgecolor=DEEP[k], alpha=0.68, linewidth=1.1
                )
        for ln in ax.lines:
            ln.set_zorder(3)
            if ln.get_linewidth() < 1.5:
                ln.set_color(INK)
    elif kind == "scatter":
        ax.collections[0].set(
            facecolor=FILL[0], edgecolor=DEEP[0], linewidth=0.85, alpha=0.85
        )
        ax.lines[0].set(color=DEEP[1], linewidth=1.6)
        ax.legend(loc="lower right")
        ax.texts[0].set(
            fontsize=10,
            bbox=dict(facecolor="white", alpha=0.9, edgecolor="none", pad=2),
        )
    elif kind == "heatmap":
        for t in ax.texts:
            t.set(
                weight="bold",
                color="white" if abs(float(t.get_text())) >= 0.82 else INK,
            )
        # 为斜置的列名与统计口径各留一行。
        fig.subplots_adjust(bottom=0.27, top=0.96)
    if ax.get_legend():
        legend_style(ax.get_legend())
    if kind != "heatmap":
        fig.subplots_adjust(
            bottom=0.246 if config.get("uncertainty") else 0.19,
            top=0.84 if kind in ("bar", "stacked", "line") else 0.95,
        )
    if kind == "bar":
        ax.tick_params(labelsize=8.4)
        ax.xaxis.label.set_size(9.8)
        ax.yaxis.label.set_size(9.8)
        fig.subplots_adjust(
            left=0.115,
            right=0.985,
            top=0.862,
            bottom=0.29 if config.get("gallery") else 0.25,
        )
    if fig.texts:
        fig.texts[-1].set(fontsize=7.6 if kind == "bar" else 8.6, color="#52606D")
