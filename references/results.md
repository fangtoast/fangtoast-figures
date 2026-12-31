# 结果图选择与真实数据接入

优先使用本包内的 FangToast 重构版。八个通用图与英文柱图的合成 CSV 和配置见[示例目录](../assets/gallery)。可用中文字体时默认运行中文示例，`--english` 使用英文样例。所有自带数据均为合成示例。

```sh
python "<skill>/scripts/render.py" line --out figures/demo
python "<skill>/scripts/render.py" line --csv experiment.csv --config plot.json --kind measured --source "run-27 / validation / seeds 1-5" --out figures/run-27
```

把 [配置示例](../assets/config.json) 复制到项目，替换 xlabel、ylabel、title、figsize 和 uncertainty。示例中的 5 个种子仅说明格式。按实际实验写来源与区间，禁止把 SD 当成置信区间。没有区间用 curve 或 columns。自带 CSV 必填 --kind measured 或 synthetic。输出写入 `<out>/<图型>`，包含三种图件和记录输入摘要、配置、来源及哈希的 manifest.json。用户的原始数据保留在项目中。

| 图型 | CSV 必填列 | 含义 |
|---|---|---|
| raincloud、box、violin | group,value | 逐样本，一组至少两个观测。箱体为四分位距，中线为中位数，须线采用 1.5 IQR 规则 |
| bar | category,series,value,sd | 柱高和非负标准差，每个组合一行。可设置 show_values 和 value_decimals |
| bar_en | 内置英文坐标示例 | 自定义英文柱图使用 bar |
| columns | category,series,value | 普通分组柱 |
| stacked | category,series,value | 同类各项非负且合计 100%，容差 0.05 |
| line | series,x,mean,lower,upper | 数值横轴，区间含均值，不自动估算置信水平 |
| curve | series,x,value | 按实际 x 排序连线 |
| scatter | observed,predicted | 同单位观测和预测，标注 1:1、R²、RMSE 和样本量 |
| heatmap | row,column,value | 同序、完整、对称的 Pearson 相关矩阵，对角线为 1 |
| dual | group,baseline,proposed,score | 两组柱和右轴曲线。配置 baseline、proposed、score 为相应图例及右轴名 |
| sd | group,run1,run2,run3 | 三次重复的均值和样本标准差，分母为 2 |
| interval | group,estimate,lower,upper | 给定端点与估计值，保留原始单位 |
| score | baseline,proposed,score | 两种方法的散点，颜色对应第三个数值，配置 score 为色条名 |

CSV 使用 UTF-8，首行列名，按首次出现顺序分组。多张图保持同一系列顺序。样本重复先确认聚合规则。真实数据的误差定义、检验方法与单位随图交付。图形过密时先调整 figsize、标签换行和子图数量。

复杂科研图、数学建模和回归分析见 [多面板模板](advanced.md)。
