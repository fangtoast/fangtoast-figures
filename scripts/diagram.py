"""使用 JSON 坐标和端口生成可编辑框图。"""

import re
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle
from theme import plt, COLORS, INK


def canvas(w, h):
    fig = plt.figure(figsize=(w / 100, h / 100))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.axis("off")
    return fig, ax


def rounded(ax, x, y, w, h, color, border, radius=10, ls="-", lw=1.5):
    return ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            fc=color,
            ec=border,
            lw=lw,
            ls=ls,
        )
    )


def draw(spec):
    w, h = spec["size"]
    fig, ax = canvas(w, h)
    ports = {}
    checks = []
    for panel in spec.get("panels", []):
        x, y, u, v = panel["box"]
        c = COLORS.get(panel.get("color", "ink"), INK)
        rounded(
            ax, x, y, u, v, "white", c, 14, "--" if panel.get("dash") else "-"
        ).set_gid("panel-" + panel["id"])
        ax.text(
            x + 16,
            y + 22,
            panel["title"],
            va="center",
            weight="bold",
            color=c,
            fontsize=13,
        )
    for node in spec["nodes"]:
        key = node["id"]
        if key in ports or not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]*", key):
            raise ValueError(f"节点 ID 重复或无效 {key}")
        x, y, u, v = node["box"]
        if min(x, y) < 0 or min(u, v) <= 0 or x + u > w or y + v > h:
            raise ValueError(f"节点超出画布 {key}")
        a, b = x + u / 2, y + v / 2
        ports[key] = {"W": (x, b), "E": (x + u, b), "N": (a, y), "S": (a, y + v)}
        f, c = COLORS["diagram"][node["role"]]
        shape = node.get("shape", "box")
        if shape == "box":
            obj = rounded(ax, x, y, u, v, f, c)
        elif shape == "circle":
            if u != v:
                raise ValueError("圆节点的宽高需要相等")
            obj = ax.add_patch(Circle((a, b), u / 2, fc=f, ec=c, lw=1.5))
        elif shape in ("encoder", "decoder"):
            left, right = (0, v * 0.18) if shape == "encoder" else (v * 0.18, 0)
            obj = ax.add_patch(
                Polygon(
                    [
                        (x, y + left),
                        (x + u, y + right),
                        (x + u, y + v - right),
                        (x, y + v - left),
                    ],
                    fc=f,
                    ec=c,
                    lw=1.5,
                )
            )
        else:
            raise ValueError(shape)
        obj.set_gid("node-" + key)
        label = ax.text(
            a,
            b,
            node["label"],
            ha="center",
            va="center",
            fontsize=node.get("font", 12),
            weight="bold",
            color=INK,
        )
        label.set_gid("label-" + key)
        checks.append((key, obj, label))

    def port(s):
        name, p = s.split(".")
        return ports[name][p]

    for i, edge in enumerate(spec["edges"]):
        route = [port(edge["from"]), *edge.get("via", []), port(edge["to"])]
        col = COLORS.get(edge.get("color", "ink"), INK)
        if len(route) > 2:
            ax.plot(
                *zip(*route[:-1]),
                color=col,
                lw=1.6,
                ls="--" if edge.get("dash") else "-",
                gid=f"route-{i}",
            )
        arrow = FancyArrowPatch(
            route[-2],
            route[-1],
            arrowstyle="-|>",
            mutation_scale=14,
            shrinkA=0,
            shrinkB=1,
            lw=1.6,
            color=col,
            linestyle="--" if edge.get("dash") else "-",
        )
        arrow.set_gid(f"arrow-{i}")
        ax.add_patch(arrow)
    for x, y, t in spec.get("labels", []):
        ax.text(x, y, t, ha="center", va="center", fontsize=10, color=INK)
    fig.canvas.draw()
    for key, obj, label in checks:
        bb = obj.get_window_extent()
        txt = label.get_window_extent()
        if txt.width > bb.width - 5 or txt.height > bb.height - 4:
            raise ValueError(f"请扩大节点或换行 {key}")
    return fig


def swatches():
    fig, ax = canvas(978, 452)
    rows = [("Results · fill", COLORS["fill"]), ("Results · line", COLORS["line"])]
    for j, name in enumerate(("fill", "stroke")):
        rows.append(
            ("Diagram · " + name, [pair[j] for pair in COLORS["diagram"].values()])
        )
    for i, (title, colors) in enumerate(rows):
        y = 52 + i * 95
        ax.text(10, y + 22, title, va="center", weight="bold", fontsize=12)
        for j, c in enumerate(colors):
            x = 176 + j * 133
            rounded(ax, x, y, 117, 44, c, INK, 6, lw=0.75)
            ax.text(x + 58, y + 63, c, va="center", ha="center", fontsize=10)
    for j, key in enumerate(COLORS["diagram"]):
        ax.text(
            234 + j * 133, 19, key.capitalize(), ha="center", weight="bold", fontsize=11
        )
    for j, key in enumerate(("ink", "grid", "background", "accent")):
        x = 10 + 242 * j
        rounded(ax, x, 418, 33, 26, COLORS[key], INK, 5, lw=0.75)
        ax.text(x + 43, 431, key + "  " + COLORS[key], va="center", fontsize=10)
    return fig
