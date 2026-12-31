"""FangToast Figures 命令行入口。输出到调用项目，不依赖原工作区。"""

from pathlib import Path
import argparse, csv, hashlib, json, sys, warnings

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from theme import (
    ASSETS,
    CJK,
    COLORS,
    DEEP,
    FILL,
    INK,
    MARKS,
    STYLES,
    plt,
    setup,
    frame,
    legend_style,
    palette,
    finish_single,
    bar_edge,
)
from plots import PLOTS, FIELDS, require_colors, num, grid_values, unique
import diagram

DIAGRAMS = ("pipeline", "branches", "feedback")
EXTRA = {
    "curve": "series x value",
    "columns": "category series value",
    "dual": "group baseline proposed score",
    "sd": "group run1 run2 run3",
    "interval": "group estimate lower upper",
    "score": "baseline proposed score",
}
FIELDS.update({k: tuple(fields.split()) for k, fields in EXTRA.items()})
DEFAULTS = {
    "bar": ("Case", "Metric", "Mean ± sample SD, n = 8 per group"),
    "line": ("Iteration", "Metric", "Pointwise 95% t intervals, n = 12 per point"),
    "stacked": ("Setting", "Share (%)", ""),
    "heatmap": ("", "", "Pearson correlation"),
    "scatter": ("Observed", "Predicted", ""),
    "dual": ("Group", "Rate (%)", ""),
    "sd": ("Group", "Rate (%)", "Mean ± sample SD, n = 3"),
    "interval": ("Group", "Change (percentage points)", "Provided endpoints"),
    "score": ("Baseline (%)", "Proposed (%)", ""),
    "curve": ("Iteration", "Metric", ""),
    "columns": ("Case", "Metric", ""),
}


def read_data(path, kind):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(FIELDS[kind]) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV 缺少字段 {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("空 CSV")
    for row in rows:
        for k in FIELDS[kind]:
            if not (row.get(k) or "").strip():
                raise ValueError(f"空字段 {k}")
    return rows


def extra(kind, fig, ax, rows, cfg):
    def col(key):
        return np.array([num(r, key) for r in rows])

    idx = np.arange(len(rows))
    if kind in ("sd", "dual", "interval"):
        if len(unique(rows, "group")) != len(rows):
            raise ValueError("组名重复")
        ax.set_xticks(idx, [r["group"] for r in rows])
    if kind == "curve":
        series = unique(rows, "series")
        require_colors(series, DEEP)
        for name, color in zip(series, palette("line", rows)["colors"]):
            j = DEEP.index(color)
            pts = sorted(
                (num(r, "x"), num(r, "value")) for r in rows if r["series"] == name
            )
            if len(set(x for x, y in pts)) != len(pts) or len(pts) < 2:
                raise ValueError("每条曲线需要至少两个不同 x，禁止重复")
            ax.plot(
                *zip(*pts),
                marker=MARKS[j],
                ls=STYLES[j],
                color=DEEP[j],
                mfc=FILL[j],
                lw=2,
                label=name,
            )
    elif kind == "columns":
        categories, names, values, _ = grid_values(rows, "category", "series", "value")
        require_colors(names, FILL)
        w = 0.8 / len(names)
        for j, (name, color) in enumerate(zip(names, palette("bar", rows)["colors"])):
            ax.bar(
                np.arange(len(categories)) + (j - (len(names) - 1) / 2) * w,
                values[:, j],
                0.92 * w,
                fc=FILL[DEEP.index(color)],
                ec=bar_edge(FILL[DEEP.index(color)]),
                lw=1.15,
                label=name,
            )
        ax.set_xticks(range(len(categories)), categories)
    elif kind == "sd":
        runs = np.stack([col(k) for k in ("run1", "run2", "run3")])
        ax.errorbar(
            idx,
            runs.mean(0),
            yerr=runs.std(0, ddof=1),
            fmt="-o",
            color=DEEP[1],
            mfc=FILL[1],
            capsize=4,
        )
    elif kind == "interval":
        y, lo, hi = map(col, ("estimate", "lower", "upper"))
        if np.any((lo > y) | (hi < y)):
            raise ValueError("区间须包含点估计")
        ax.axhline(0, color=INK, lw=1)
        ax.errorbar(
            idx,
            y,
            yerr=[y - lo, hi - y],
            fmt="o",
            color=DEEP[2],
            mfc=FILL[2],
            capsize=4,
        )
    elif kind == "dual":
        handles = []
        for j, key in enumerate(("baseline", "proposed")):
            handles.append(
                ax.bar(
                    idx + (j - 0.5) * 0.36,
                    col(key),
                    0.36,
                    fc=FILL[j],
                    ec=bar_edge(FILL[j]),
                    lw=1.15,
                    label=cfg.get(key, key.title()),
                )
            )
        right = ax.twinx()
        right.set_ylabel(cfg.get("score", "Score"), color=DEEP[3])
        handles += right.plot(
            idx,
            col("score"),
            "--o",
            color=DEEP[3],
            mfc=FILL[3],
            label=cfg.get("score", "Score"),
        )
        legend_style(
            ax.legend(
                handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3
            )
        )
    elif kind == "score":
        pts = ax.scatter(
            col("baseline"),
            col("proposed"),
            c=col("score"),
            cmap="PuBuGn",
            ec=INK,
            s=65,
        )
        fig.colorbar(pts, ax=ax, label=cfg.get("score", "Score"))
    if kind in ("curve", "columns"):
        legend_style(ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3))
    frame(ax, "both" if kind in ("score", "curve") else "y")


def plot(kind, rows, cfg, synthetic):
    cn = cfg.get("gallery", False)
    if kind == "bar":
        cfg.setdefault("figsize", [5.1, 3.55 if cn else 3.2])
    fig, ax = plt.subplots(figsize=cfg.get("figsize", [7.4, 4.8]))
    fig.subplots_adjust(
        left=0.12, right=0.86 if kind == "dual" else 0.96, top=0.82, bottom=0.24
    )
    ax.set(xlabel=cfg.get("xlabel", ""), ylabel=cfg.get("ylabel", ""))
    note = "Synthetic example" if synthetic else ""
    if cn:
        note = "合成演示数据 · 仅用于模板展示" if synthetic else ""
    if cfg.get("uncertainty"):
        note += (("\n" if cn else "  ·  ") if note else "") + cfg["uncertainty"]
    fig.text(
        0.5,
        0.035 if cn else 0.027,
        note,
        ha="center",
        va="bottom",
        fontsize=9,
        color="#52606D",
    )
    if kind in PLOTS:
        if cfg.get("grid", kind != "heatmap"):
            ax.grid(
                axis="y", color="#D0D0D0", linestyle="--", linewidth=0.65, alpha=0.7
            )
        pal = palette(kind, rows)
        PLOTS[kind][2](fig, ax, rows, pal, cfg)
        finish_single(fig, ax, kind, cfg)
    else:
        extra(kind, fig, ax, rows, cfg)
    if cfg.get("title"):
        top = fig.subplotpars.top
        fig.subplots_adjust(top=top - 0.12)
        fig.suptitle(cfg["title"], weight="bold")
    return fig


def render(k, args):
    setup()
    out = args.out / k
    meta = {"template": k, "style": "FangToast"}
    if k == "palette":
        fig = diagram.swatches()
        meta["palette"] = COLORS
    elif k in DIAGRAMS or k == "diagram":
        spec = json.loads(
            (args.spec or ASSETS / (k + ".json")).read_text(encoding="utf-8-sig")
        )
        fig = diagram.draw(spec)
        meta["spec"] = spec
    else:
        gallery = k == "bar_en" or (
            k in PLOTS and not args.csv and CJK and not args.english
        )
        if k == "bar_en":
            k = "bar"
        path = args.csv or ASSETS / (
            (k if k in PLOTS or k in ("curve", "columns") else "paired") + ".csv"
        )
        if gallery:
            path = ASSETS / "gallery" / (k + ".csv")
        rows = read_data(path, k)
        if args.csv:
            cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
            if k in ("line", "bar", "sd", "interval") and not cfg.get("uncertainty"):
                raise ValueError("请在配置中用 uncertainty 写明区间或误差棒的含义")
        elif gallery:
            cfg = json.loads(
                (ASSETS / "gallery" / (meta["template"] + ".json")).read_text(
                    encoding="utf8"
                )
            )
            cfg["gallery"] = meta["template"] != "bar_en"
        else:
            x, y, n = DEFAULTS.get(k, ("Group", "Metric", ""))
            cfg = dict(xlabel=x, ylabel=y, uncertainty=n, show_values=True)
        meta.update(
            config=cfg,
            data_kind=args.kind or "synthetic",
            source=args.source or "Bundled synthetic example",
            data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            rows=len(rows),
        )
        fig = plot(k, rows, cfg, meta["data_kind"] == "synthetic")
        k = meta["template"]
    out.mkdir(parents=True, exist_ok=True)
    meta["files"] = {}
    for ext in ["svg", "png", "pdf"]:
        target = out / (k + "." + ext)
        fig.savefig(
            target,
            bbox_inches="tight",
            pad_inches=0.14,
            dpi=300,
            metadata={"Creator": "FangToast Figures"},
        )
        meta["files"][target.name] = hashlib.sha256(target.read_bytes()).hexdigest()
    plt.close(fig)
    (out / "manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(k, flush=True)


if __name__ == "__main__":
    options = [*FIELDS, *DIAGRAMS, "palette"]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("template", choices=[*options, "diagram", "all", "bar_en"])
    p.add_argument("--english", action="store_true", help="通用示例使用英文标签")
    p.add_argument("--out", type=Path, default=Path("fangtoast-output"))
    p.add_argument("--spec", type=Path)
    p.add_argument("--csv", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--kind", choices=["synthetic", "measured"])
    p.add_argument("--source")
    args = p.parse_args()
    if bool(args.spec) != (args.template == "diagram"):
        p.error("自定义框图使用 diagram --spec 文件.json")
    if any([args.csv, args.kind, args.source, args.config]):
        if args.template not in FIELDS or not all(
            [args.csv, args.config, args.kind, (args.source or "").strip()]
        ):
            p.error("自带数据请指定单个图型和 --csv --config --kind --source")
    if CJK and not args.english:
        options.append("bar_en")
    warnings.filterwarnings("error", message="Glyph .*missing from font.*")
    for k in options if args.template == "all" else [args.template]:
        render(k, args)
