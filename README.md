<h1 align="center">FangToast Figures</h1>

<p align="center"><strong>让模型框图和实验结果用同一套配色说话。</strong><br>
Editable scientific diagrams and plots for Python and Codex.</p>

<p align="center">
  <a href="https://github.com/fangtoast/fangtoast-figures/releases"><img alt="GitHub Release" src="https://img.shields.io/github/v/release/fangtoast/fangtoast-figures?color=007E78"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3F6FA5">
  <a href="LICENSE"><img alt="Code license MIT" src="https://img.shields.io/badge/code-MIT-6C4C94"></a>
</p>

<p align="center">
  <a href="docs/gallery/README.md">重绘画廊</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/usage.md#作为-codex-技能使用">安装 Codex 技能</a> ·
  <a href="references/results.md">结果图字段</a> ·
  <a href="references/style.md">配色规范</a>
</p>

[![MoE-FD 重绘案例，左侧为原图，右侧为 FangToast 风格](docs/gallery/moe.png)](docs/gallery/README.md#02-moe-fd)

**原图 → FangToast** ｜ [点云压缩](docs/gallery/README.md#01-unipcgc) · [场景图生成](docs/gallery/README.md#02-moe-fd) · [视频检索双例](docs/gallery/README.md#03a-holmes) · [桥梁监测](docs/gallery/README.md#04-杨泗港长江大桥)

用 JSON 定义框图，用 CSV 绘制结果。FangToast 同时导出可编辑的 SVG、300 dpi PNG 和 PDF。可以直接运行 Python，也可以在 Codex 中用自然语言调用。上方是人工重绘案例，下方的模板可以在本机运行。

## 快速开始

准备 Git 和 Python 3.10+，推荐在 Python 3.12 虚拟环境中运行。[查看各平台安装步骤](docs/usage.md#快速开始)

```sh
git clone https://github.com/fangtoast/fangtoast-figures.git
cd fangtoast-figures
python -m pip install -r requirements.txt
python scripts/render.py branches
python scripts/render.py line --english
```

打开 `fangtoast-output/branches/branches.svg` 查看框图，打开 `fangtoast-output/line/line.png` 查看曲线。每组输出的 `manifest.json` 记录数据来源、配置和文件哈希。

[![可运行的双分支融合模板](docs/previews/branches.png)](assets/branches.json)

已经[安装技能](docs/usage.md#作为-codex-技能使用)的用户可以直接在 Codex 中输入下面的请求。

> $fangtoast-figures 用 results.csv 绘制分组柱图。柱高取均值，误差棒表示 8 次独立重复的样本标准差。输出到 figures，保留可编辑文字。

## 用自己的数据画图

点击图例查看对应的合成 CSV。替换数据前，先核对列名、单位和误差棒含义。

| 折线与区间带 · `line` | 分组柱与误差棒 · `bar` |
| --- | --- |
| [![折线图](docs/previews/line.png)](assets/line.csv) | [![分组柱图](docs/previews/bar.png)](assets/bar.csv) |
| **雨云图 · `raincloud`** | **观测与预测 · `scatter`** |
| [![雨云图](docs/previews/raincloud.png)](assets/raincloud.csv) | [![预测散点图](docs/previews/scatter.png)](assets/scatter.csv) |

| 想做什么 | 从这里开始 |
| --- | --- |
| 画流程、双分支或反馈框图 | [3 个框图模板与节点坐标](references/diagrams.md) |
| 画分布、误差、趋势或相关性 | [14 种结果图的字段约定](references/results.md) · [替换 CSV](docs/usage.md#用自己的数据) |
| 组合多幅统计图 | [34 个高级示例与额外依赖](references/advanced.md) |
| 统一多张图的颜色 | [查看色卡](docs/previews/palette.png) · [读取颜色 JSON](assets/palette.json) |

## 反馈与贡献

欢迎在 [Issues](https://github.com/fangtoast/fangtoast-figures/issues) 提交图型建议或渲染问题。报告问题时，请附 Python 版本、绘图命令、脱敏的最小输入和预期效果。提交代码前请运行 `python -m unittest discover -s tests`。

## 许可

代码、通用模板和合成示例采用 [MIT 许可](LICENSE)。[重绘画廊](docs/gallery/README.md#如何复用) 中的对比图另作展示，包含第三方参考图和照片，不属于 MIT 授权范围。
