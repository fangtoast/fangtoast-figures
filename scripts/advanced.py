"""用历史脚本的合成数据和原有统计过程重绘数学建模与科研示例。"""

from pathlib import Path
import os, sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "panels")]
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("family", choices=["建模", "参考复现", "科研"])
parser.add_argument("keys", nargs="*", help="科研子图 ID 或建模编号")
parser.add_argument("--out", type=Path, default=Path("fangtoast-output"))
args = parser.parse_args()
OUT = args.out
for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ[key] = "2"
import numpy as np
import mathmodel_plot_style as house
import theme as pl
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.container import BarContainer
from matplotlib.text import Text
from matplotlib.patches import Patch

deep, fill = pl.DEEP, pl.FILL
COLORS = tuple(
    deep + ["#27669A", "#963B60", "#007E78", "#7052AD", "#BE7A18", "#52606D"]
)
PASTEL = tuple(
    fill + ["#CCE5F6", "#F8D1C9", "#C9E9DC", "#E6DDF6", "#FAE3C2", "#E0E6EC"]
)
scheme = house.ColorScheme(
    "fangtoast", COLORS, PASTEL, deep[0], deep[1], fill[5], deep[4]
)
house.COLOR_SCHEMES["fangtoast"] = scheme
house.apply_color_scheme(scheme)
house.PALETTE["blue_secondary"] = deep[0]
house.SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "fangtoast_seq", ["#F7FBFF", fill[0], deep[0], "#19395E"]
)
house.DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "fangtoast_div", [deep[0], "#FFFFFF", deep[1]]
)
house.GRID_STYLE.update(color=pl.GRID, linewidth=0.75, alpha=1)

if not pl.CJK:
    parser.error("请先安装中文字体，例如 Noto Sans CJK SC")
pl.setup()


def pastel(p):
    face = to_hex(p.get_facecolor()).upper()
    if face in COLORS:
        p.set_facecolor(PASTEL[COLORS.index(face)])
    p.set_edgecolor(pl.INK)
    p.set_linewidth(0.82)


def finish(fig, stem, formats=None, dpi=300, **kwargs):
    stem = Path(stem)
    if stem.name.startswith("06_九区域"):
        fig.axes[0].get_legend().remove()
        fig.subplots_adjust(top=0.887)
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            ncol=4,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.965),
            fontsize=10,
        )
        top = max(ax.get_ylim()[1] for ax in fig.axes)
        for ax in fig.axes:
            ax.set_ylim(0, top * 1.25)
            ax.set_xticks([1990, 2000, 2010, 2020])
        fig.supxlabel("Year", y=0.028)
    for ax in fig.axes:
        if (
            ax.axison
            and ax.name == "rectilinear"
            and ax.get_label() != "<colorbar>"
            and ax.get_frame_on()
        ):
            pl.frame(ax, lw=1.1 if len(fig.axes) > 9 else 1.35)
        for bc in ax.containers:
            if isinstance(bc, BarContainer):
                for p in bc.patches:
                    pastel(p)
        for ln in ax.lines:
            c = to_hex(ln.get_color()).upper()
            if c in COLORS and ln.get_marker() in ("s", "o", "^", "v", "D", "d"):
                ln.set(
                    markerfacecolor=PASTEL[COLORS.index(c)],
                    markeredgecolor=c,
                    markeredgewidth=1.1,
                )
    for leg in [*fig.legends, *[ax.get_legend() for ax in fig.axes if ax.get_legend()]]:
        pl.legend_style(leg)
        for p in leg.legend_handles:
            if isinstance(p, Patch):
                pastel(p)
    for text in fig.findobj(Text):
        text.set_fontfamily(pl.FONT)

    if not any("演示" in t.get_text() or "合成" in t.get_text() for t in fig.texts):
        fig.text(
            0.5,
            -0.01,
            "合成演示数据 · 仅用于展示图形",
            ha="center",
            va="top",
            fontsize=9,
            color="#52606D",
        )
    if (
        args.keys
        and args.family == "建模"
        and not stem.name.startswith(tuple(args.keys))
    ):
        plt.close(fig)
        return []
    paths = []
    for suffix in ("png", "svg", "pdf"):
        path = stem.with_suffix("." + suffix)
        fig.savefig(
            path,
            dpi=220 if max(fig.get_size_inches()) > 12 else 300,
            bbox_inches="tight",
            pad_inches=0.12,
        )
        paths.append(path)
    plt.close(fig)
    print(stem.name, flush=True)
    return paths


house.save_figure = finish


def demo(out):
    import generate_demo_gallery as m

    if any(k not in ("01", "02", "03", "04", "05", "06") for k in args.keys):
        parser.error("编号范围 01 到 06")
    rng = np.random.default_rng(m.SEED)
    plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 15})
    m.figure_exploration(rng, out)
    m.figure_validation(rng, out)
    _, points, mask = m.figure_decision(rng, out)
    m.figure_structure(rng, out)
    m.figure_publication_extensions(rng, out)
    fig, ax = plt.subplots(figsize=(6, 4.4))
    for i, (subset, title) in enumerate([(~mask, "可行解"), (mask, "Pareto 前沿")]):
        ax.scatter(
            *points[subset].T,
            facecolors=fill[i],
            edgecolors=deep[i],
            linewidths=0.8,
            s=39 if i else 18,
            alpha=0.97 if i else 0.7,
            label=title,
        )
    ax.set(xlabel="成本（越小越好）", ylabel="风险（越小越好）")
    ax.legend()
    pl.frame(ax, "both")
    np.savetxt(
        out / "pareto.csv",
        np.c_[points, mask],
        delimiter=",",
        header="cost,risk,pareto",
        comments="",
    )
    finish(fig, out / "05_Pareto前沿")


def reference(out):
    import reproduce_reference_gallery as m

    if args.keys:
        parser.error("参考复现按整组运行")
    m._significance = lambda *args, **kw: None

    # 多色方案对比使用同一论文色板的不同排列，样本抽取顺序不变。
    def variation(name):
        shift = list(house.COLOR_SCHEMES).index(name) % 5

        def ordered(seq):
            return seq[shift:5] + seq[:shift] + seq[5:]

        return house.ColorScheme(
            "fangtoast" + str(shift + 1),
            ordered(COLORS),
            ordered(PASTEL),
            deep[0],
            deep[1],
            fill[-1],
            deep[4],
        )

    m.get_color_scheme = variation
    rng = np.random.default_rng(m.SEED)
    for func in [
        m.figure_01_regression_marginals,
        m._figure_model_validation,
        m.figure_05_global_shap,
        m.figure_06_dependence_grid,
        m.figure_07_main_interaction_bars,
        m.figure_08_interaction_matrix,
        m._figure_pair_interactions,
        m._figure_interaction_network,
        m._figure_shap_heatmap,
        m._figure_local_waterfalls,
        m.figure_04_pdp_grid,
    ]:
        func(rng, out, scheme)
    for j, pair in enumerate(
        [
            ("teal_rose", "blue_gold"),
            ("blue_rose", "blue_gold"),
            ("orange_purple", "journal"),
        ],
        9,
    ):
        m._pair_matrix_variant_pair(rng, out, f"{j:02}_残差与相关矩阵", pair)
    m.figure_12_raincloud_palette_grid(rng, out)
    m.figure_13_raincloud_single(rng, out, scheme)


def research(out):
    import research_figure_gallery as m

    # 将同一模型的网格点合并为一次预测，保留原始样本、置换及自助法抽样顺序。
    def batch_pdp(model, x_reference, feature, grid):
        work = np.tile(x_reference, (len(grid), 1))
        work[:, feature] = np.repeat(grid, len(x_reference))
        return model.predict(work).reshape(len(grid), len(x_reference)).mean(axis=1)

    m._pdp_values = batch_pdp
    if set(args.keys) - set(m.FIGURE_KEYS):
        parser.error(str(m.FIGURE_KEYS))
    children = np.random.SeedSequence(m.SEED).spawn(len(m.FIGURE_KEYS))
    for key, child in zip(m.FIGURE_KEYS, children):
        if args.keys and key not in args.keys:
            continue
        files, metadata = m.FIGURE_BUILDERS[key](
            out,
            palette="fangtoast",
            formats=["png", "svg", "pdf"],
            rng=np.random.default_rng(child),
            fast=False,
        )
        m._write_json(out / (key + ".json"), metadata)


if __name__ == "__main__":
    for name, fn in [("建模", demo), ("参考复现", reference), ("科研", research)]:
        if args.family != name:
            continue
        folder = OUT / name
        folder.mkdir(exist_ok=True, parents=True)
        with plt.rc_context():
            fn(folder)
