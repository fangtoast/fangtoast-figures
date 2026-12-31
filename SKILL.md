---
name: fangtoast-figures
description: 使用 FangToast 风格绘制、复刻或统一科研框图、网络架构图和实验结果图，提取配色，制作原图对比，交付可编辑 SVG、PNG 和 PDF。适用于用户指定 FangToast、提供科研图参考、需要 CSV 结果可视化或论文系列图统一样式时。
---

# FangToast Figures

先确认任务落在框图、数据结果或配色。沿用用户指定的图意、语言、画幅和文件格式。默认输出到当前项目内的独立目录，保留可修改的输入与绘图脚本。

## 入口

以本文件所在目录为技能根目录。从目标项目执行下列命令，将 `<skill>` 替换成实际技能路径。Python 3.10+，缺少依赖时在项目虚拟环境安装 `python -m pip install -r "<skill>/requirements.txt"`。脚本不依赖原仓库、系统盘符或网络服务。

```sh
python "<skill>/scripts/render.py" palette --out figures
python "<skill>/scripts/render.py" branches --out figures
python "<skill>/scripts/render.py" all --out examples
```

- 框图见 [框图与参考复刻](references/diagrams.md)。先列清模块、端口、箭头、残差路径、公式与图例。将最接近的 JSON 复制到目标项目再改。复杂布局可直接写分组 SVG。
- 实验图见 [图型与数据契约](references/results.md)。按实际字段选图。示例均为合成数据，不能冒充项目结果。保留单位、样本量、误差定义、数据来源和分组顺序。只在存在检验依据时显示显著性。
- 多面板回归、SHAP、PDP、数学建模、时间趋势见 [高级模板](references/advanced.md)。
- 风格和颜色见 [视觉规范](references/style.md) 与 [色值表](assets/palette.json)。如只需配色，直接提供配对色值和角色，不必运行全套模板。

## 验收

默认检查每张 SVG 的文字可编辑性、PNG 的实际观感和 PDF 裁切。对照原图检查端点与方向，检查图例、标签、负值、误差棒和分图顺序。中文缺字先处理字体。指出截图保留区域、近似重建内容和合成数据。用简短链接交付，按需给出重绘命令。
