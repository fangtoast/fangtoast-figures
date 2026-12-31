# FangToast Figures

**把流程图和实验结果画成一套。** 用 JSON 描述模块和连线，用 CSV 提供实验数据，导出可编辑 SVG、300 dpi PNG 和 PDF。

FangToast Figures is a standalone Python toolkit and Codex skill for editable scientific diagrams and plots. All examples use synthetic data.

[快速开始](#快速开始) · [作为 Codex 技能使用](#作为-codex-技能使用) · [图型与字段](references/results.md) · [配色](references/style.md) · [版本发布](https://github.com/fangtoast/fangtoast-figures/releases)

![双分支编码与融合示例](docs/previews/branches.png)

| 折线与区间带 | 分组柱与误差棒 |
| --- | --- |
| ![折线](docs/previews/line.png) | ![分组柱](docs/previews/bar.png) |
| 雨云图 | 观测与预测 |
| ![雨云图](docs/previews/raincloud.png) | ![预测散点](docs/previews/scatter.png) |

以上图件由仓库内的通用框图模板和合成数据生成。示例用于展示绘图方法。

## 快速开始

准备 Python 3.10 或更高版本和 Git。推荐 Python 3.12。也可以从 [Releases](https://github.com/fangtoast/fangtoast-figures/releases) 下载源码后，在解压目录执行安装命令。

```sh
git clone https://github.com/fangtoast/fangtoast-figures.git
cd fangtoast-figures
python -m venv .venv
```

Windows PowerShell 执行 `.\.venv\Scripts\Activate.ps1`，macOS 或 Linux 执行 `source .venv/bin/activate`。然后运行以下命令。

```sh
python -m pip install -r requirements.txt
python scripts/render.py branches
python scripts/render.py line --english
```

打开 `fangtoast-output/branches/branches.svg` 或 `fangtoast-output/line/line.png` 查看结果。同一目录中还有 PDF 和 `manifest.json`。清单记录模板、来源、配置和文件哈希。相同图型重复运行会更新同名文件，比较多个版本时请分别传入 `--out`。

## 作为 Codex 技能使用

把包含 [SKILL.md](SKILL.md) 的仓库根目录放在用户技能目录下。若已经克隆，可以直接复制该目录，省去第二次下载。以下示例采用默认技能路径。

**Windows PowerShell**

```powershell
git clone https://github.com/fangtoast/fangtoast-figures.git "$HOME/.codex/skills/fangtoast-figures"
python -m pip install -r "$HOME/.codex/skills/fangtoast-figures/requirements.txt"
```

**macOS / Linux**

```sh
git clone https://github.com/fangtoast/fangtoast-figures.git ~/.codex/skills/fangtoast-figures
python -m pip install -r ~/.codex/skills/fangtoast-figures/requirements.txt
```

如已设置 `CODEX_HOME`，请使用其下的 `skills` 目录。依赖安装在绘图项目使用的 Python 环境中。在新会话中可以直接这样说。

> $fangtoast-figures 请用 results.csv 绘制分组柱图。柱高为均值，误差棒为 8 次独立重复的样本标准差。另画一张双分支融合框图，保留可编辑文字，输出到 figures 目录。

## 用自己的数据

先用仓库内的合成数据验证输入和输出。命令中的 `--kind synthetic` 会在图上标明示例性质。

```sh
python scripts/render.py line --csv assets/line.csv --config assets/gallery/line.json --kind synthetic --source "Built-in example, 12 replicates" --out figures/demo
```

该命令使用中文坐标轴。没有中文字体时，可用下方英文配置。将配置保存为 `plot.json`，并按你的实验修改轴名、单位和区间说明。

```json
{
  "xlabel": "Iteration",
  "ylabel": "Score",
  "uncertainty": "Pointwise 95% t intervals, n = 12",
  "figsize": [7.4, 4.8]
}
```

```sh
python scripts/render.py line --csv results.csv --config plot.json --kind measured --source "Experiment 07, validation split" --out figures/experiment-07
```

`line` 的五列为 `series,x,mean,lower,upper`，上下界直接来自 CSV。没有区间时，使用 `curve` 和 `series,x,value`。不要把样本标准差、标准误和置信区间混用。更多输入约定见 [结果图字段表](references/results.md)。

## 选择图型

| 用途 | 模板 ID |
| --- | --- |
| 流程、分支、反馈 | `pipeline`、`branches`、`feedback` |
| 原始分布 | `raincloud`、`violin`、`box` |
| 分组、误差棒、占比 | `columns`、`bar`、`stacked` |
| 曲线、双轴、重复测量、区间 | `curve`、`line`、`dual`、`sd`、`interval` |
| 预测散点、连续着色、相关矩阵 | `scatter`、`score`、`heatmap` |
| 色卡 | `palette` |

运行 `python scripts/render.py all --english` 可生成全部基础模板的英文示例。省略 `--english` 时，通用结果图会根据本机字体选择中文或英文。

### 修改框图

复制 [branches.json](assets/branches.json) 为 `network.json`。修改节点的 `label`、`box` 与边的 `via`，然后执行下面的命令。节点、连线和标签都有独立 SVG ID。

```sh
python scripts/render.py diagram --spec network.json --out figures/model
```

[框图坐标、端口和自定义流程](references/diagrams.md)

### 多面板与高级统计示例

高级入口提供 6 张数学建模示例、19 张回归与特征解释示例、9 张科研组合图。部分示例会在本机训练模型，建议先指定一个子图。需要中文字体和额外依赖。

```sh
python -m pip install -r requirements-advanced.txt
python scripts/advanced.py 科研 timeseries --out figures
```

[高级模板与数据替换说明](references/advanced.md) · [合成数据生成脚本](scripts/make_examples.py)

## 配色与字体

![FangToast 色卡](docs/previews/palette.png)

[颜色 JSON](assets/palette.json) · [视觉规范](references/style.md)

英文优先使用 Comic Sans MS 或 Comic Neue，缺少时回退到 DejaVu Sans。中文建议安装微软雅黑或 Noto Sans CJK SC。仓库不分发字体文件。SVG 保留文字，换设备编辑时请确认字体可用。

## 验证与许可

```sh
python -m unittest discover -s tests
```

示例脚本默认在本地运行。发布研究图前，请核对输入来源、单位、统计方法和图例。代码和本仓库的通用示例采用 [MIT License](LICENSE)。外部依赖、字体和使用者自行导入的素材适用各自的许可。
