"""从固定随机种子重新生成通用示例。只在明确调用本脚本时更新示例 CSV。"""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import t

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def save(folder, name, header, rows):
    with (folder / f"{name}.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def main():
    rng = np.random.default_rng(170923)
    names = ["Baseline", "Variant", "Proposed"]
    bars, lines, scatter, samples, stacked = [], [], [], [], []
    for i, label in enumerate("ABCD"):
        for j, method in enumerate(names):
            values = rng.normal([12, 18, 14, 21][i] + [0, 3, 6][j], 1.25, 8)
            bars.append(
                [
                    f"Case {label}",
                    method,
                    round(values.mean(), 4),
                    round(values.std(ddof=1), 4),
                ]
            )
        for v in rng.normal([12, 17, 13, 19][i], [1.2, 2, 3.1, 1.6][i], 60):
            samples.append([f"Group {label}", round(v, 4)])
        for j, v in enumerate(
            rng.multinomial(100, [0.25 + i * 0.08, 0.35, 0.4 - i * 0.08])
        ):
            stacked.append([f"Case {label}", f"Stage {j+1}", v])
    for j, method in enumerate(names):
        for step in range(0, 101, 10):
            mean = 0.35 + (0.35 + j * 0.09) * (1 - np.exp(-step / (32 - j * 4)))
            values = rng.normal(mean, 0.038, 12)
            error = t.ppf(0.975, 11) * values.std(ddof=1) / np.sqrt(12)
            lines.append(
                [
                    method,
                    step,
                    *[round(values.mean() + e, 6) for e in (0, -error, error)],
                ]
            )
    for x in rng.uniform(0, 10, 160):
        scatter.append([round(x, 5), round(x + rng.normal(0, 0.68), 5)])
    x, y, z = rng.normal(size=(3, 160))
    corr = np.corrcoef([x, x + y, -x + 0.6 * z, y + z, y - z])
    heat = [
        [f"F{i+1}", f"F{j+1}", round(corr[i, j], 6)] for i in range(5) for j in range(5)
    ]
    for folder in [ASSETS, ASSETS / "gallery"]:
        save(folder, "bar", "category series value sd", bars)
        save(folder, "line", "series x mean lower upper", lines)
        save(folder, "stacked", "category series value", stacked)
        save(folder, "scatter", "observed predicted", scatter)
        save(folder, "heatmap", "row column value", heat)
        for key in ["box", "violin", "raincloud"]:
            save(folder, key, "group value", samples)
    save(ASSETS, "curve", "series x value", [row[:3] for row in lines])
    save(ASSETS, "columns", "category series value", [row[:3] for row in bars])
    paired = []
    for i, label in enumerate("ABCDE"):
        runs = rng.integers(40 + i * 5, 63 + i * 5, size=3)
        estimate = round(rng.normal(i * 0.6, 0.5), 2)
        paired.append(
            [
                label,
                33 + i * 7,
                round(runs.mean(), 2),
                round(rng.uniform(0.2, 0.85), 2),
                *runs,
                estimate,
                round(estimate - 0.7, 2),
                round(estimate + 1.2, 2),
            ]
        )
    save(
        ASSETS,
        "paired",
        "group baseline proposed score run1 run2 run3 estimate lower upper",
        paired,
    )


if __name__ == "__main__":
    main()
